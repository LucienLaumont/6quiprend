"""Entraînement PPO en self-play.

Exemple :
    python -m rl.train --run run1 --iterations 300
Suivi en direct : python -m server puis http://127.0.0.1:8000/training
Fichiers : checkpoints/<run>/metrics.jsonl, run.json, last.pt et best.pt (meilleure évaluation).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch

from agents import CountingAgent, RandomAgent, SmallestGapAgent
from engine import DeckMode

from .evaluate import evaluate
from .model import PolicyValueNet, load_model, save_model
from .ppo import PPOConfig, build_batch, ppo_update
from .rollout import RolloutConfig, collect


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entraîner l'IA par PPO en self-play")
    p.add_argument("--run", default=time.strftime("run-%Y%m%d-%H%M%S"))
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--games", type=int, default=256, help="manches parallèles par itération")
    p.add_argument("--players", type=int, nargs="+", default=[4])
    p.add_argument("--modes", nargs="+", default=["reduced", "full"], choices=[m.value for m in DeckMode])
    p.add_argument("--self-play-prob", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--snapshot-every", type=int, default=20)
    p.add_argument("--max-snapshots", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-rounds", type=int, default=400)
    p.add_argument("--init", help="checkpoint de départ (reprise d'entraînement)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path("checkpoints") / args.run
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    model = load_model(args.init, device) if args.init else PolicyValueNet(args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    ppo_cfg = PPOConfig(lr=args.lr, ent_coef=args.ent_coef, epochs=args.epochs, minibatch=args.minibatch)
    roll_cfg = RolloutConfig(
        games=args.games,
        players=args.players,
        modes=[DeckMode(m) for m in args.modes],
        self_play_prob=args.self_play_prob,
    )
    heuristics = [CountingAgent(), CountingAgent(), SmallestGapAgent(), RandomAgent(args.seed)]
    snapshots: list[PolicyValueNet] = []
    eval_players = args.players[0]

    # Fichiers lus en direct par le tableau de bord (python -m server, page /training).
    metrics_path = out / "metrics.jsonl"
    metrics_path.write_text("")
    run_info = {
        "run": args.run,
        "status": "running",
        "device": str(device),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
    }
    _write_json(out / "run.json", run_info)

    best_gap = float("inf")
    total_samples = 0
    start = time.perf_counter()
    print(f"Entraînement '{args.run}' sur {device}, sorties dans {out}")
    try:
        for it in range(1, args.iterations + 1):
            lr = args.lr * (1 - 0.9 * (it - 1) / args.iterations)  # décroissance linéaire jusqu'à 10 %
            for group in optimizer.param_groups:
                group["lr"] = lr

            t0 = time.perf_counter()
            trajs, stats = collect(model, heuristics + snapshots, roll_cfg, rng, device)
            t1 = time.perf_counter()
            batch = build_batch(trajs, ppo_cfg, device)
            metrics = ppo_update(model, optimizer, batch, ppo_cfg)
            t2 = time.perf_counter()
            total_samples += stats.samples

            if it % args.snapshot_every == 0:
                snapshots.append(copy.deepcopy(model).eval())
                snapshots = snapshots[-args.max_snapshots :]

            row = {
                "iteration": it,
                "samples": total_samples,
                **stats.as_dict(),
                **{k: round(v, 5) for k, v in metrics.items()},
                "lr": lr,
                "rollout_seconds": round(t1 - t0, 2),
                "update_seconds": round(t2 - t1, 2),
                "decisions_per_second": round(stats.samples / max(t2 - t0, 1e-6)),
                "snapshots": len(snapshots),
            }
            line = (
                f"it {it:4d} | {total_samples / 1e6:6.2f}M décisions | têtes/manche {stats.mean_penalty:5.2f}"
                f" | entropie {metrics['entropy']:.2f} | kl {metrics['kl']:.4f}"
            )

            if it % args.eval_every == 0 or it == args.iterations:
                results = evaluate(model, "counting", eval_players, n_rounds=args.eval_rounds)
                gap = sum(r.gap for r in results) / len(results)
                row["eval"] = {
                    r.mode.value: {
                        "rl": round(r.rl_mean, 3),
                        "ci95": round(r.rl_ci95, 3),
                        "opponents": round(r.opp_mean, 3),
                        "gap": round(r.gap, 3),
                    }
                    for r in results
                }
                row["eval_gap"] = round(gap, 3)
                line += " || vs counting : " + " / ".join(f"{r.mode.value} {r.gap:+.2f}" for r in results)
                save_model(model, out / "last.pt", iteration=it, args=vars(args))
                if gap < best_gap:
                    best_gap = gap
                    save_model(model, out / "best.pt", iteration=it, args=vars(args), eval_gap=gap)
                    row["best"] = True
                    line += "  ★"

            row["seconds"] = round(time.perf_counter() - start, 1)
            print(f"{line} | {row['seconds']:.0f}s", flush=True)
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        run_info["status"] = "done"
    except KeyboardInterrupt:
        run_info["status"] = "stopped"
        print("Interrompu.")
    finally:
        run_info["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        run_info["best_gap"] = best_gap if best_gap != float("inf") else None
        _write_json(out / "run.json", run_info)

    print(f"Meilleur écart vs counting : {best_gap:+.2f} têtes/manche ({out / 'best.pt'})")


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    main()
