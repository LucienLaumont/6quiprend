"""Évaluer un réseau contre des joueurs heuristiques.

Exemple :
    python -m rl.evaluate checkpoints/run1/best.pt --opponent counting --games 2000
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass

from agents import make_agent
from arena import run_tournament
from engine import DeckMode, GameConfig

from .agent import RLAgent
from .model import PolicyValueNet


@dataclass
class EvalResult:
    mode: DeckMode
    rl_mean: float
    rl_ci95: float
    opp_mean: float

    @property
    def gap(self) -> float:
        """Têtes par manche de l'IA moins celles des adversaires (négatif = l'IA fait mieux)."""
        return self.rl_mean - self.opp_mean

    def __str__(self) -> str:
        return (
            f"{self.mode.value:<8} IA {self.rl_mean:5.2f} ± {self.rl_ci95:.2f}"
            f"  adversaires {self.opp_mean:5.2f}  écart {self.gap:+.2f}"
        )


def evaluate(
    model: PolicyValueNet,
    opponent: str = "counting",
    n_players: int = 4,
    modes=(DeckMode.REDUCED, DeckMode.FULL),
    n_rounds: int = 400,
    seed: int = 12345,
) -> list[EvalResult]:
    """IA au siège 0 (jeu glouton) contre n-1 adversaires, sur n_rounds manches indépendantes."""
    rl = RLAgent(copy.deepcopy(model).cpu(), greedy=True)
    results = []
    for mode in modes:
        config = GameConfig(n_players=n_players, mode=mode, max_rounds=1)
        agents = [rl] + [make_agent(opponent, seed=seed + i) for i in range(1, n_players)]
        stats = run_tournament(config, agents, n_rounds, seed=seed)
        opp = [x for s in stats[1:] for x in s.round_penalties]
        results.append(EvalResult(mode, stats[0].mean, stats[0].ci95, sum(opp) / len(opp)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluer un modèle entraîné")
    parser.add_argument("checkpoint")
    parser.add_argument("--opponent", default="counting")
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--games", type=int, default=2000, help="nombre de manches")
    args = parser.parse_args()
    agent = RLAgent.from_checkpoint(args.checkpoint)
    for r in evaluate(agent.model, args.opponent, args.players, n_rounds=args.games):
        print(r)


if __name__ == "__main__":
    main()
