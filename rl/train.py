"""Entraînement PPO en self-play.

Exemples :
    python -m rl.train --run partie-v1 --iterations 300                      # parties complètes, objectif victoire
    python -m rl.train --run partie-v1 --init checkpoints/cards-v2/best.pt   # en repartant d'un modèle
    python -m rl.train --run manche --episode round --reward absolute --win-bonus 0   # ancien objectif

Suivi en direct : python -m server puis http://127.0.0.1:8000/training
Fichiers : checkpoints/<run>/metrics.jsonl, run.json, last.pt, best.pt (meilleure évaluation moyenne)
et, en objectif victoire, best-<mode>.pt (meilleur modèle pour chaque mode de jeu).

Évaluation pendant l'entraînement :
    episode=game  : taux de victoire en parties complètes contre 3 counting (format duplicate,
                    donnes de validation : graines différentes de celles de l'évaluation finale) ;
    episode=round : écart de têtes par manche contre counting.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import torch

from agents import CountingAgent, RandomAgent, SmallestGapAgent
from engine import DeckMode

from .evaluate import evaluate
from .model import PolicyValueNet, load_model, save_model
from .ppo import PPOConfig, build_batch, ppo_update
from .rollout import RolloutConfig, collect

VALIDATION_SEED = 5_000_000  # donnes de validation (sélection du meilleur modèle)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entraîner l'IA par PPO en self-play")
    p.add_argument("--run", default=time.strftime("run-%Y%m%d-%H%M%S"))
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--episode", choices=["game", "round"], default="game")
    p.add_argument("--reward", choices=["relative", "absolute"], default="relative")
    p.add_argument("--win-bonus", type=float, default=1.0)
    p.add_argument("--target", type=int, default=66, help="score de fin de partie")
    p.add_argument("--games", type=int, default=128, help="épisodes parallèles par itération")
    p.add_argument("--players", type=int, nargs="+", default=[4])
    p.add_argument("--modes", nargs="+", default=["reduced", "full"], choices=[m.value for m in DeckMode])
    p.add_argument("--self-play-prob", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lam", type=float, default=0.95, help="GAE : plus bas = crédit plus local, moins de bruit")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--snapshot-every", type=int, default=20)
    p.add_argument("--max-snapshots", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-rounds", type=int, default=400, help="episode=round : manches d'évaluation")
    p.add_argument("--eval-deals", type=int, default=60, help="episode=game : donnes d'évaluation par mode")
    p.add_argument("--eval-workers", type=int, default=None)
    p.add_argument("--init", help="checkpoint de départ (reprise d'entraînement)")
    p.add_argument(
        "--value-warmup",
        type=int,
        default=0,
        help="itérations initiales où seule la tête valeur apprend (utile avec --init et un nouvel objectif)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def evaluate_games(path: Path, args: argparse.Namespace) -> tuple[dict, float]:
    """Taux de victoire en parties complètes contre counting ; renvoie (détails, score de sélection)."""
    from evaluation import run_benchmark

    details = {}
    for mode in args.modes:
        r = run_benchmark(
            f"rl:{path.as_posix()}",
            "counting",
            n_players=args.players[0],
            mode=mode,
            deals=args.eval_deals,
            target=args.target,
            seed=VALIDATION_SEED,
            workers=args.eval_workers,
        )
        details[mode] = {
            "win": round(r.win_rate.mean, 4),
            "win_ci95": round(r.win_rate.ci95, 4),
            "chance": round(r.chance_win_rate, 4),
            "rank": round(r.rank.mean, 3),
            "score_gap": round(r.score_gap.mean, 3),
            "score_gap_ci95": round(r.score_gap.ci95, 3),
            "heads_per_round": round(r.heads_per_round.mean, 3),
        }
    score = sum(d["win"] for d in details.values()) / len(details)
    return details, score


def main() -> None:
    args = parse_args()
    out = Path("checkpoints") / args.run
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    model = load_model(args.init, device) if args.init else PolicyValueNet(args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    ppo_cfg = PPOConfig(
        lr=args.lr, gamma=args.gamma, lam=args.lam, ent_coef=args.ent_coef, epochs=args.epochs, minibatch=args.minibatch
    )
    roll_cfg = RolloutConfig(
        games=args.games,
        players=args.players,
        modes=[DeckMode(m) for m in args.modes],
        self_play_prob=args.self_play_prob,
        episode=args.episode,
        reward=args.reward,
        win_bonus=args.win_bonus if args.episode == "game" else 0.0,
        target_score=args.target,
    )
    heuristics = [CountingAgent(), CountingAgent(), SmallestGapAgent(), RandomAgent(args.seed)]
    snapshots: list[PolicyValueNet] = []
    if args.init:
        snapshots.append(copy.deepcopy(model).eval())  # le modèle de départ rejoint le pool d'adversaires

    # Fichiers lus en direct par le tableau de bord (python -m server, page /training).
    metrics_path = out / "metrics.jsonl"
    metrics_path.write_text("")
    run_info = {
        "run": args.run,
        "status": "running",
        "device": str(device),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "objective": "win" if args.episode == "game" else "heads",
        "args": vars(args),
    }
    _write_json(out / "run.json", run_info)

    best = None  # meilleure valeur de sélection (victoires : max ; têtes : min)
    best_modes: dict[str, dict] = {}  # mode -> {"win", "iteration"} : un modèle par mode

    def keep_best_per_mode(details: dict, it: int) -> list[str]:
        improved = []
        for mode, d in details.items():
            if mode not in best_modes or d["win"] > best_modes[mode]["win"]:
                best_modes[mode] = {"win": d["win"], "iteration": it}
                save_model(model, out / f"best-{mode}.pt", iteration=it, args=vars(args), eval_score=d["win"], mode=mode)
                improved.append(mode)
        run_info["best_modes"] = best_modes
        return improved
    total_samples = 0
    start = time.perf_counter()
    print(f"Entraînement '{args.run}' sur {device} ({args.episode}, récompense {args.reward}), sorties dans {out}")

    if args.init and args.episode == "game":
        # Point de départ mesuré sur les mêmes donnes : l'entraînement doit faire mieux que ça.
        save_model(model, out / "last.pt", iteration=0, args=vars(args))
        details, score = evaluate_games(out / "last.pt", args)
        row0 = {"iteration": 0, "samples": 0, "eval_games": details, "eval_win": round(score, 4), "baseline": True, "seconds": 0.0}
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row0) + "\n")
        print("it    0 | point de départ || victoires vs counting : " + " / ".join(
            f"{m} {d['win']:.0%}±{d['win_ci95']:.0%}" for m, d in details.items()), flush=True)
        best = score
        save_model(model, out / "best.pt", iteration=0, args=vars(args), eval_score=score)
        keep_best_per_mode(details, 0)

    try:
        for it in range(1, args.iterations + 1):
            lr = args.lr * (1 - 0.9 * (it - 1) / args.iterations)  # décroissance linéaire jusqu'à 10 %
            for group in optimizer.param_groups:
                group["lr"] = lr

            t0 = time.perf_counter()
            trajs, stats = collect(model, heuristics + snapshots, roll_cfg, rng, device)
            t1 = time.perf_counter()
            batch = build_batch(trajs, ppo_cfg, device)
            warmup = it <= args.value_warmup
            metrics = ppo_update(model, optimizer, batch, replace(ppo_cfg, value_only=warmup))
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
                "value_warmup": warmup,
            }
            line = f"it {it:4d} | {total_samples / 1e6:6.2f}M décisions | têtes/manche {stats.mean_penalty:5.2f}"
            if "train_win" in row:
                line += f" | victoires {row['train_win']:.0%}"
            line += f" | entropie {metrics['entropy']:.2f} | kl {metrics['kl']:.4f}"

            if it % args.eval_every == 0 or it == args.iterations:
                save_model(model, out / "last.pt", iteration=it, args=vars(args))
                if args.episode == "game":
                    t3 = time.perf_counter()
                    details, score = evaluate_games(out / "last.pt", args)
                    row["eval_games"] = details
                    row["eval_win"] = round(score, 4)
                    row["eval_seconds"] = round(time.perf_counter() - t3, 1)
                    line += " || victoires vs counting : " + " / ".join(
                        f"{m} {d['win']:.0%}±{d['win_ci95']:.0%}" for m, d in details.items()
                    )
                    improved = best is None or score > best
                    modes_improved = keep_best_per_mode(details, it)
                    if modes_improved:
                        row["best_modes"] = modes_improved
                        line += "  ★" + ",".join(modes_improved)
                else:
                    results = evaluate(model, "counting", args.players[0], n_rounds=args.eval_rounds)
                    score = sum(r.gap for r in results) / len(results)
                    row["eval"] = {
                        r.mode.value: {
                            "rl": round(r.rl_mean, 3),
                            "ci95": round(r.rl_ci95, 3),
                            "opponents": round(r.opp_mean, 3),
                            "gap": round(r.gap, 3),
                        }
                        for r in results
                    }
                    row["eval_gap"] = round(score, 3)
                    line += " || vs counting : " + " / ".join(f"{r.mode.value} {r.gap:+.2f}" for r in results)
                    improved = best is None or score < best
                if improved:
                    best = score
                    save_model(model, out / "best.pt", iteration=it, args=vars(args), eval_score=score)
                    row["best"] = True
                    line += "  ★"
                run_info["best"] = best
                _write_json(out / "run.json", run_info)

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
        run_info["best"] = best
        if args.episode != "game":
            run_info["best_gap"] = best
        _write_json(out / "run.json", run_info)

    print(f"Meilleure évaluation : {best} ({out / 'best.pt'})")


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    main()
