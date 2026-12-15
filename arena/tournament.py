"""Faire s'affronter des joueurs sur de nombreuses parties et mesurer leurs résultats."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from agents import Agent
from engine import Game, GameConfig, Phase, RoundEnded


def play_game(config: GameConfig, agents: Sequence[Agent], seed: int | None = None) -> Game:
    """Joue une partie complète et renvoie l'état final."""
    if len(agents) != config.n_players:
        raise ValueError(f"{config.n_players} joueurs attendus, {len(agents)} fournis")
    for agent in agents:
        agent.new_game()
    game = Game(config, seed=seed)
    while game.phase != Phase.GAME_OVER:
        if game.phase == Phase.ROUND_OVER:
            game.next_round()
        for agent in agents:
            if getattr(agent, "oracle", False):  # mesure du plafond : ce joueur voit les vraies mains
                agent.true_hands = [list(h) for h in game.hands]
        choices = {p: agents[p].choose_card(game.view(p)) for p in range(game.n_players)}
        game.submit_cards(choices)
        while game.phase == Phase.CHOOSE_ROW:
            player, _ = game.pending_choice  # type: ignore[misc]
            game.choose_row(player, agents[player].choose_row(game.view(player)))
    return game


def play_games_lockstep(tables: Sequence[tuple[GameConfig, Sequence[Agent], int | None]]) -> list[Game]:
    """Joue plusieurs parties en même temps, tour par tour : (configuration, joueurs, graine) par table.

    À chaque tour, toutes les décisions de cartes d'un même joueur (même objet) sont demandées
    d'un coup à sa méthode `choose_cards(vues)` s'il en a une : un conseiller simule alors
    toutes ses décisions dans un seul lot (GPU). Mêmes règles et mêmes donnes que play_game ;
    les joueurs ne doivent pas garder d'état propre à une partie.
    """
    games = []
    for config, agents, seed in tables:
        if len(agents) != config.n_players:
            raise ValueError(f"{config.n_players} joueurs attendus, {len(agents)} fournis")
        for agent in agents:
            agent.new_game()
        games.append(Game(config, seed=seed))
    while True:
        for g in games:
            if g.phase == Phase.ROUND_OVER:
                g.next_round()
        live = [i for i, g in enumerate(games) if g.phase == Phase.CHOOSE_CARDS]
        if not live:
            return games
        requests: dict[int, tuple[Agent, list[tuple[int, int]]]] = {}
        for i in live:
            for p, agent in enumerate(tables[i][1]):
                requests.setdefault(id(agent), (agent, []))[1].append((i, p))
        choices: dict[int, dict[int, int]] = {i: {} for i in live}
        for agent, reqs in requests.values():
            views = [games[i].view(p) for i, p in reqs]
            if hasattr(agent, "choose_cards"):
                hands = [[list(h) for h in games[i].hands] for i, _ in reqs] if getattr(agent, "oracle", False) else None
                cards = agent.choose_cards(views, true_hands=hands)
            else:
                cards = [agent.choose_card(v) for v in views]
            for (i, p), c in zip(reqs, cards):
                choices[i][p] = c
        for i in live:
            g, agents = games[i], tables[i][1]
            g.submit_cards(choices[i])
            while g.phase == Phase.CHOOSE_ROW:
                player, _ = g.pending_choice  # type: ignore[misc]
                g.choose_row(player, agents[player].choose_row(g.view(player)))


@dataclass
class SeatStats:
    name: str
    round_penalties: list[int] = field(default_factory=list)
    wins: float = 0.0  # les égalités sont partagées
    games: int = 0

    @property
    def mean(self) -> float:
        return sum(self.round_penalties) / len(self.round_penalties)

    @property
    def ci95(self) -> float:
        """Demi-largeur de l'intervalle de confiance à 95 % sur la moyenne."""
        n = len(self.round_penalties)
        if n < 2:
            return float("nan")
        m = self.mean
        var = sum((x - m) ** 2 for x in self.round_penalties) / (n - 1)
        return 1.96 * math.sqrt(var / n)

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0


def run_tournament(
    config: GameConfig, agents: Sequence[Agent], n_games: int, seed: int = 0
) -> list[SeatStats]:
    stats = [SeatStats(a.name) for a in agents]
    for g in range(n_games):
        game = play_game(config, agents, seed=seed + g)
        for event in game.events:
            if isinstance(event, RoundEnded):
                for p, pen in enumerate(event.penalties):
                    stats[p].round_penalties.append(pen)
        winners = game.winners()
        for p in range(config.n_players):
            stats[p].games += 1
            if p in winners:
                stats[p].wins += 1 / len(winners)
    return stats


def format_stats(stats: Sequence[SeatStats]) -> str:
    lines = [f"{'siège':<6}{'joueur':<16}{'têtes/manche':>18}{'victoires':>12}"]
    for i, s in enumerate(stats):
        lines.append(
            f"{i:<6}{s.name:<16}{s.mean:>10.2f} ± {s.ci95:<5.2f}{s.win_rate * 100:>11.1f}%"
        )
    return "\n".join(lines)
