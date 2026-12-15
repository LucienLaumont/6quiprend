"""Évaluer un joueur sur parties complètes (format duplicate) et enregistrer un rapport.

Exemples :
    python -m evaluation rl:checkpoints/cards-v2/best.pt --opponents counting smallest_gap random
    python -m evaluation counting --opponents smallest_gap --players 3 4 6 --deals 300
    python -m evaluation "search:checkpoints/cards-v2/best.pt?samples=16" --baseline rl:checkpoints/cards-v2/best.pt

Avec --baseline, le second joueur est évalué sur les mêmes donnes et une comparaison appariée
(différence donne par donne, intervalle de confiance, p-valeur) est ajoutée au rapport.
Les rapports sont écrits dans reports/ et affichés sur la page /evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .benchmark import run_benchmark
from .compare import compare

TEST_SEED = 1_000_000  # donnes de test (jamais utilisées pour choisir un modèle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation sur parties complètes")
    parser.add_argument("candidate", help="joueur évalué (ex. counting, rl:chemin/best.pt, search:chemin/best.pt?samples=16)")
    parser.add_argument("--baseline", help="joueur de comparaison, évalué sur les mêmes donnes")
    parser.add_argument("--opponents", nargs="+", default=["counting"])
    parser.add_argument("--players", type=int, nargs="+", default=[4])
    parser.add_argument("--modes", nargs="+", default=["reduced", "full"])
    parser.add_argument("--deals", type=int, default=200, help="donnes par configuration")
    parser.add_argument("--target", type=int, default=66)
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--lockstep",
        action="store_true",
        help="toutes les parties avancent ensemble (conseillers simulés en un seul lot ; avec search:...?device=cuda)",
    )
    parser.add_argument("--name", help="nom du rapport (par défaut : dérivé du candidat)")
    args = parser.parse_args()

    start = time.perf_counter()
    results = []
    name = args.name or re.sub(r"[^\w.-]+", "_", args.candidate.replace("checkpoints/", "").replace("/best.pt", ""))
    out = Path("reports") / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    created = time.strftime("%Y-%m-%d %H:%M:%S")

    def save(results: list) -> float:
        report = {
            "name": name,
            "candidate": args.candidate,
            "baseline": args.baseline,
            "created": created,
            "seconds": round(time.perf_counter() - start, 1),
            "deals": args.deals,
            "seed": args.seed,
            "target": args.target,
            "results": results,
        }
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report["seconds"]
    for opponent in args.opponents:
        for n in args.players:
            for mode in args.modes:
                run = lambda who: run_benchmark(  # noqa: E731
                    who, opponent, n, mode, args.deals, args.target, seed=args.seed, workers=args.workers,
                    lockstep=args.lockstep,
                )
                r = run(args.candidate)
                print(r.summary(), flush=True)
                entry = r.to_dict()
                if args.baseline:
                    b = run(args.baseline)
                    print(b.summary(), flush=True)
                    c = compare(r, b)
                    print(c.summary(), flush=True)
                    entry["baseline"] = b.to_dict()
                    entry["comparison"] = c.to_dict()
                print()
                results.append(entry)
                seconds = save(results)  # après chaque configuration : une interruption ne perd rien

    print(f"Rapport : {out} ({seconds} s)")


if __name__ == "__main__":
    main()
