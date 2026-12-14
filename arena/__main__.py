"""Lancer un tournoi en ligne de commande.

Exemple :
    python -m arena counting smallest_gap random random --games 500 --mode reduced
    python -m arena rl:checkpoints/run1/best.pt counting counting counting --games 500
"""

from __future__ import annotations

import argparse
import time

from agents import AGENT_NAMES, make_agent
from engine import DeckMode, GameConfig

from .tournament import format_stats, run_tournament


def main() -> None:
    parser = argparse.ArgumentParser(description="Tournoi entre joueurs")
    parser.add_argument(
        "agents",
        nargs="+",
        help=f"un joueur par siège : {', '.join(AGENT_NAMES)} ou rl:chemin/vers/modele.pt",
    )
    parser.add_argument("--games", type=int, default=200, help="nombre de parties")
    parser.add_argument("--mode", choices=[m.value for m in DeckMode], default="reduced")
    parser.add_argument("--target", type=int, default=66, help="score de fin de partie")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = GameConfig(
        n_players=len(args.agents), mode=DeckMode(args.mode), target_score=args.target
    )
    agents = [make_agent(name, seed=args.seed + i) for i, name in enumerate(args.agents)]
    start = time.perf_counter()
    stats = run_tournament(config, agents, args.games, seed=args.seed)
    elapsed = time.perf_counter() - start
    n_rounds = len(stats[0].round_penalties)
    print(f"{args.games} parties, {n_rounds} manches, mode {args.mode}, {elapsed:.1f} s\n")
    print(format_stats(stats))


if __name__ == "__main__":
    main()
