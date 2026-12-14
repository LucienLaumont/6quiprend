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
        choices = {p: agents[p].choose_card(game.view(p)) for p in range(game.n_players)}
        game.submit_cards(choices)
        while game.phase == Phase.CHOOSE_ROW:
            player, _ = game.pending_choice  # type: ignore[misc]
            game.choose_row(player, agents[player].choose_row(game.view(player)))
    return game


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
