"""Banc d'évaluation sur parties complètes, en format « duplicate ».

Principe :
- une « donne » = une graine qui fixe toutes les distributions de cartes de la partie
  (le mélange ne dépend que de la graine, pas des coups joués) ;
- chaque donne est jouée n fois (n = nombre de joueurs), le candidat occupant tour à tour
  chaque siège face aux mêmes adversaires : la chance de la distribution s'annule ;
- les intervalles de confiance sont calculés au niveau de la donne (les n parties d'une
  même donne ne sont pas indépendantes), avec une loi normale sur les moyennes par donne.

Indicateurs pour le candidat :
- taux de victoire (égalités partagées), à comparer au hasard : 1/n ;
- rang moyen (1 = premier) ;
- écart de score final avec la moyenne des adversaires (négatif = mieux) ;
- têtes ramassées par manche.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from statistics import mean, stdev

from agents import make_agent
from arena import play_game, play_games_lockstep
from engine import DeckMode, GameConfig, RoundEnded

_AGENTS: dict[str, object] = {}  # cache par processus


def _agent(spec: str):
    if spec not in _AGENTS:
        _AGENTS[spec] = make_agent(spec, seed=0)
    return _AGENTS[spec]


@dataclass
class GameRecord:
    deal: int
    seat: int
    win: float
    rank: float
    score: int
    opp_mean_score: float
    rounds: int
    heads_per_round: float


def play_deal(task: tuple) -> list[GameRecord]:
    """Joue une donne avec le candidat à chaque siège."""
    candidate, opponent, n_players, mode, target, deal = task
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    config = GameConfig(n_players=n_players, mode=DeckMode(mode), target_score=target)
    records = []
    for seat in range(n_players):
        game = play_game(config, _seating(candidate, opponent, n_players, seat), seed=deal)
        records.append(_record(game, deal, seat))
    return records


def _seating(candidate: str, opponent: str, n_players: int, seat: int) -> list:
    agents = [_agent(opponent) for _ in range(n_players)]
    agents[seat] = _agent(candidate)
    return agents


def _record(game, deal: int, seat: int) -> GameRecord:
    scores = game.scores
    n_players = len(scores)
    winners = game.winners()
    better = sum(s < scores[seat] for s in scores)
    ties = sum(s == scores[seat] for s in scores)  # soi-même compris
    rounds = sum(isinstance(e, RoundEnded) for e in game.events)
    return GameRecord(
        deal=deal,
        seat=seat,
        win=1 / len(winners) if seat in winners else 0.0,
        rank=better + (ties + 1) / 2,  # rang moyen en cas d'égalité
        score=scores[seat],
        opp_mean_score=(sum(scores) - scores[seat]) / (n_players - 1),
        rounds=rounds,
        heads_per_round=scores[seat] / rounds,
    )


def play_deals_lockstep(tasks: list[tuple]) -> list[list[GameRecord]]:
    """Toutes les donnes × sièges jouées ensemble dans ce processus (conseillers sur un seul lot)."""
    tables, keys = [], []
    for candidate, opponent, n_players, mode, target, deal in tasks:
        config = GameConfig(n_players=n_players, mode=DeckMode(mode), target_score=target)
        for seat in range(n_players):
            tables.append((config, _seating(candidate, opponent, n_players, seat), deal))
            keys.append((deal, seat))
    games = play_games_lockstep(tables)
    by_deal: dict[int, list[GameRecord]] = {}
    for (deal, seat), game in zip(keys, games):
        by_deal.setdefault(deal, []).append(_record(game, deal, seat))
    return [by_deal[t[-1]] for t in tasks]


@dataclass
class Metric:
    mean: float
    ci95: float  # demi-largeur de l'intervalle de confiance à 95 %

    @classmethod
    def from_deals(cls, values: list[float]) -> "Metric":
        if len(values) < 2:
            return cls(values[0] if values else float("nan"), float("nan"))
        return cls(mean(values), 1.96 * stdev(values) / math.sqrt(len(values)))

    def __str__(self) -> str:
        return f"{self.mean:.3f} ± {self.ci95:.3f}"


def _p_value_greater(m: Metric, reference: float) -> float:
    """p-valeur unilatérale de « la moyenne dépasse reference » (approximation normale)."""
    se = m.ci95 / 1.96
    if not se or math.isnan(se):
        return float("nan")
    z = (m.mean - reference) / se
    return 0.5 * math.erfc(z / math.sqrt(2))


@dataclass
class BenchmarkResult:
    candidate: str
    opponent: str
    n_players: int
    mode: str
    target: int
    deals: int
    games: int
    win_rate: Metric
    rank: Metric
    score_gap: Metric
    heads_per_round: Metric
    chance_win_rate: float
    p_value: float  # H0 : le candidat ne gagne pas plus souvent que le hasard (1/n)
    records: list[GameRecord] = field(default_factory=list, repr=False)

    def summary(self) -> str:
        return (
            f"{self.candidate} vs {self.opponent} ×{self.n_players - 1} | {self.mode} | "
            f"{self.deals} donnes, {self.games} parties\n"
            f"  victoires       {self.win_rate.mean:6.1%} ± {self.win_rate.ci95:.1%}"
            f"   (hasard : {self.chance_win_rate:.1%}, p = {self.p_value:.2g})\n"
            f"  rang moyen      {self.rank}\n"
            f"  écart de score  {self.score_gap}   (négatif = mieux que les adversaires)\n"
            f"  têtes/manche    {self.heads_per_round}"
        )

    def to_dict(self, with_records: bool = False) -> dict:
        d = asdict(self)
        if not with_records:
            d.pop("records")
        return d


def run_benchmark(
    candidate: str,
    opponent: str,
    n_players: int = 4,
    mode: str = "reduced",
    deals: int = 200,
    target: int = 66,
    seed: int = 1_000_000,
    workers: int | None = None,
    lockstep: bool = False,
) -> BenchmarkResult:
    """lockstep=True : toutes les parties avancent ensemble dans ce processus (conseiller sur GPU,
    `search:...?device=cuda`) ; sinon une donne par tâche, réparties sur plusieurs processus."""
    tasks = [(candidate, opponent, n_players, mode, target, seed + d) for d in range(deals)]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if lockstep:
        results = play_deals_lockstep(tasks)
    elif workers == 1:
        results = [play_deal(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(play_deal, tasks, chunksize=max(1, deals // (workers * 4))))
    return summarize(candidate, opponent, n_players, mode, target, results)


def summarize(
    candidate: str, opponent: str, n_players: int, mode: str, target: int, results: list[list[GameRecord]]
) -> BenchmarkResult:
    """Indicateurs et intervalles de confiance à partir des parties, groupées par donne."""
    deals = len(results)
    records = [r for deal in results for r in deal]
    per_deal = lambda key: [mean(getattr(r, key) for r in deal) for deal in results]  # noqa: E731
    win = Metric.from_deals(per_deal("win"))
    gaps = [mean(r.score - r.opp_mean_score for r in deal) for deal in results]
    return BenchmarkResult(
        candidate=candidate,
        opponent=opponent,
        n_players=n_players,
        mode=mode,
        target=target,
        deals=deals,
        games=len(records),
        win_rate=win,
        rank=Metric.from_deals(per_deal("rank")),
        score_gap=Metric.from_deals(gaps),
        heads_per_round=Metric.from_deals(per_deal("heads_per_round")),
        chance_win_rate=1 / n_players,
        p_value=_p_value_greater(win, 1 / n_players),
        records=records,
    )
