"""Collecte d'expérience : de nombreux épisodes joués en parallèle.

Un épisode est soit une manche isolée (episode="round"), soit une partie complète jusqu'au
score cible (episode="game"). Chaque siège est occupé soit par l'apprenant (le réseau en
cours d'entraînement, dont on enregistre les décisions), soit par un adversaire tiré du
« pool » : joueurs heuristiques ou anciennes versions figées du réseau.

Récompenses (multipliées par reward_scale), attribuées à la dernière décision du joueur
avant qu'il ne ramasse :
    absolute : -(mes têtes)
    relative : -(mes têtes - moyenne des têtes des adversaires sur la même action)
               -> ramasser moins que les autres est ce qui compte ; faire ramasser les autres aussi.
Bonus de fin de partie (episode="game") : win_bonus × (part de victoire - 1/n), centré sur 0.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence, Union

import numpy as np
import torch

from agents import Agent
from engine import HAND_SIZE, CardsRevealed, DeckMode, Game, GameConfig, Phase, RoundEnded, RowTaken

from .encoding import decode, encode
from .model import PolicyValueNet

LEARNER = "learner"
Actor = Union[str, PolicyValueNet, Agent]  # LEARNER, réseau figé, ou joueur heuristique


@dataclass
class RolloutConfig:
    games: int = 256  # épisodes joués en parallèle par itération
    players: Sequence[int] = (4,)
    modes: Sequence[DeckMode] = (DeckMode.REDUCED, DeckMode.FULL)
    self_play_prob: float = 0.5  # probabilité qu'un siège soit tenu par l'apprenant
    reward_scale: float = 0.1
    episode: str = "round"  # "round" ou "game"
    reward: str = "absolute"  # "absolute" ou "relative"
    win_bonus: float = 0.0
    target_score: int = 66


@dataclass
class Trajectory:
    obs: list[np.ndarray] = field(default_factory=list)
    mask: list[np.ndarray] = field(default_factory=list)
    action: list[int] = field(default_factory=list)
    logp: list[float] = field(default_factory=list)
    value: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)


@dataclass
class RolloutStats:
    learner_rounds: int = 0
    learner_penalty: int = 0
    samples: int = 0
    # Diagnostic : d'où viennent les pénalités de l'apprenant ?
    penalty_sixth: int = 0  # en posant la 6e carte d'une rangée
    penalty_lowest: int = 0  # en jouant une carte plus basse que toutes les rangées
    takes_sixth: int = 0
    takes_lowest: int = 0
    penalty_by_turn: list[int] = field(default_factory=lambda: [0] * HAND_SIZE)
    # Parties complètes uniquement
    learner_games: int = 0
    learner_wins: float = 0.0
    chance_wins: float = 0.0  # somme des 1/n : victoires attendues au hasard
    score_gap: float = 0.0  # somme de (mon score - moyenne des adversaires)

    @property
    def mean_penalty(self) -> float:
        return self.learner_penalty / max(self.learner_rounds, 1)

    def as_dict(self) -> dict:
        n = max(self.learner_rounds, 1)
        d = {
            "train_penalty": round(self.mean_penalty, 3),
            "penalty_sixth": round(self.penalty_sixth / n, 3),
            "penalty_lowest": round(self.penalty_lowest / n, 3),
            "takes_sixth": round(self.takes_sixth / n, 3),
            "takes_lowest": round(self.takes_lowest / n, 3),
            "penalty_by_turn": [round(x / n, 3) for x in self.penalty_by_turn],
        }
        if self.learner_games:
            g = self.learner_games
            d["train_win"] = round(self.learner_wins / g, 4)
            d["train_win_chance"] = round(self.chance_wins / g, 4)
            d["train_score_gap"] = round(self.score_gap / g, 3)
        return d


@torch.no_grad()
def _infer(model: PolicyValueNet, obs: list[np.ndarray], masks: list[np.ndarray], device):
    o = torch.from_numpy(np.stack(obs)).to(device)
    m = torch.from_numpy(np.stack(masks)).to(device)
    logits, values = model(o, m)
    dist = torch.distributions.Categorical(logits=logits)
    actions = dist.sample()
    return (
        actions.cpu().numpy(),
        dist.log_prob(actions).cpu().numpy(),
        values.cpu().numpy(),
    )


def collect(
    model: PolicyValueNet,
    opponents: Sequence[Actor],
    cfg: RolloutConfig,
    rng: random.Random,
    device: torch.device | str,
) -> tuple[list[Trajectory], RolloutStats]:
    model.eval()
    full_game = cfg.episode == "game"
    games: list[Game] = []
    seats: list[list[Actor]] = []
    for _ in range(cfg.games):
        n = rng.choice(list(cfg.players))
        mode = rng.choice(list(cfg.modes))
        config = GameConfig(
            n_players=n,
            mode=mode,
            target_score=cfg.target_score,
            max_rounds=None if full_game else 1,
        )
        games.append(Game(config, seed=rng.getrandbits(32)))
        actors: list[Actor] = [
            LEARNER if (not opponents or rng.random() < cfg.self_play_prob) else rng.choice(opponents)
            for _ in range(n)
        ]
        if LEARNER not in actors:
            actors[rng.randrange(n)] = LEARNER
        for a in actors:
            if not isinstance(a, (str, PolicyValueNet)):
                a.new_game()
        seats.append(actors)

    trajs = {(g, p): Trajectory() for g, s in enumerate(seats) for p, a in enumerate(s) if a == LEARNER}
    totals = [[0] * game.n_players for game in games]  # pénalités cumulées déjà récompensées
    active = list(range(len(games)))
    stats = RolloutStats()

    while active:
        # 1. Qui doit décider ? On regroupe les demandes par réseau pour les traiter en lot.
        requests: dict[int, tuple[PolicyValueNet, list]] = {}
        decisions: dict[int, dict[int, int]] = {g: {} for g in active}
        for g in active:
            game = games[g]
            if game.phase == Phase.CHOOSE_CARDS:
                deciders = range(game.n_players)
            else:
                deciders = [game.pending_choice[0]]  # type: ignore[index]
            for p in deciders:
                actor = seats[g][p]
                view = game.view(p)
                if isinstance(actor, (str, PolicyValueNet)):
                    net = model if actor == LEARNER else actor
                    obs, mask, order = encode(view)
                    requests.setdefault(id(net), (net, []))[1].append((g, p, obs, mask, order))
                elif game.phase == Phase.CHOOSE_CARDS:
                    decisions[g][p] = actor.choose_card(view)
                else:
                    decisions[g][p] = actor.choose_row(view)

        # 2. Inférence par lot.
        for net, reqs in requests.values():
            actions, logps, values = _infer(net, [r[2] for r in reqs], [r[3] for r in reqs], device)
            for (g, p, obs, mask, order), a, lp, v in zip(reqs, actions, logps, values):
                decisions[g][p] = decode(int(a), order)[1]
                if seats[g][p] == LEARNER:
                    t = trajs[(g, p)]
                    t.obs.append(obs)
                    t.mask.append(mask)
                    t.action.append(int(a))
                    t.logp.append(float(lp))
                    t.value.append(float(v))
                    t.reward.append(0.0)

        # 3. Application dans le moteur, puis récompenses.
        still_active = []
        for g in active:
            game = games[g]
            if game.phase == Phase.CHOOSE_CARDS:
                game.submit_cards(decisions[g])
            else:
                player = game.pending_choice[0]  # type: ignore[index]
                game.choose_row(player, decisions[g][player])

            new_totals = game.total_penalties()
            deltas = [new - old for new, old in zip(new_totals, totals[g])]
            totals[g] = new_totals
            if any(deltas):
                n = game.n_players
                for p, actor in enumerate(seats[g]):
                    if actor != LEARNER:
                        continue
                    if cfg.reward == "relative":
                        others = (sum(deltas) - deltas[p]) / (n - 1)
                        r = -(deltas[p] - others)
                    else:
                        r = -deltas[p]
                    if r:
                        trajs[(g, p)].reward[-1] += r * cfg.reward_scale

            if game.phase == Phase.ROUND_OVER:
                _round_stats(game, seats[g], stats)
                game.next_round()
            elif game.phase == Phase.GAME_OVER:
                _round_stats(game, seats[g], stats)
                if full_game:
                    _game_end(game, seats[g], trajs, g, cfg, stats)
                continue
            still_active.append(g)
        active = still_active

    for t in trajs.values():
        stats.samples += len(t.action)
    return list(trajs.values()), stats


def _round_stats(game: Game, actors: list[Actor], stats: RolloutStats) -> None:
    """Statistiques de la manche qui vient de se terminer (événements depuis le dernier RoundEnded)."""
    learners = {p for p, a in enumerate(actors) if a == LEARNER}
    events = game.events
    start = len(events) - 1
    while start > 0 and not isinstance(events[start - 1], RoundEnded):
        start -= 1
    turn = 0
    for event in events[start:]:
        if isinstance(event, CardsRevealed):
            turn = event.turn
        elif isinstance(event, RowTaken) and event.player in learners:
            stats.penalty_by_turn[turn] += event.penalty
            if event.reason == "sixth":
                stats.penalty_sixth += event.penalty
                stats.takes_sixth += 1
            else:
                stats.penalty_lowest += event.penalty
                stats.takes_lowest += 1
    for p in learners:
        stats.learner_rounds += 1
        stats.learner_penalty += game.round_penalties[p]


def _game_end(game: Game, actors: list[Actor], trajs: dict, g: int, cfg: RolloutConfig, stats: RolloutStats) -> None:
    n = game.n_players
    winners = game.winners()
    for p, actor in enumerate(actors):
        if actor != LEARNER:
            continue
        win = 1 / len(winners) if p in winners else 0.0
        if cfg.win_bonus:
            trajs[(g, p)].reward[-1] += cfg.win_bonus * (win - 1 / n)
        stats.learner_games += 1
        stats.learner_wins += win
        stats.chance_wins += 1 / n
        stats.score_gap += game.scores[p] - (sum(game.scores) - game.scores[p]) / (n - 1)
