"""Exporte ce que le site statique ne peut pas calculer lui-même (à lancer en local, PyTorch requis).

    python -m pages.export

Écrit dans pages/data/ (versionné) :
    models/<nom>.json + .bin   poids des réseaux (float32, petit-boutiste) et réglages
    runs.json, runs/<nom>.json  suivi des entraînements (lu par la page Entraînement)
Les rapports d'évaluation et le classement sont lus directement dans reports/ au moment
de l'assemblage (python -m pages.build).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
MODELS = {"cards-v2": "checkpoints/cards-v2/best.pt", "victoire-v3": "checkpoints/victoire-v3/best.pt"}


def export_model(name: str, path: Path, out: Path) -> dict:
    from rl.model import load_checkpoint

    model, meta = load_checkpoint(path)
    tensors, offset, chunks = {}, 0, []
    for key, value in model.state_dict().items():
        arr = value.detach().cpu().numpy().astype("<f4")
        tensors[key] = {"shape": list(arr.shape), "offset": offset}
        offset += arr.size
        chunks.append(arr.ravel())
    out.mkdir(parents=True, exist_ok=True)
    np.concatenate(chunks).tofile(out / f"{name}.bin")
    manifest = {
        "name": name,
        "hidden": model.config["hidden"],
        "meta": {k: meta[k] for k in ("episode", "reward", "win_bonus", "reward_scale")},
        "tensors": tensors,
    }
    (out / f"{name}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def export_runs(out: Path) -> None:
    from server.app import RUNS, _read_metrics, _read_run_info

    runs = []
    (out / "runs").mkdir(parents=True, exist_ok=True)
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        info = _read_run_info(run)
        info["status"] = "done" if info["status"] in ("running", "stale") else info["status"]
        runs.append(info)
        (out / "runs" / f"{run.name}.json").write_text(
            json.dumps({"info": info, "rows": _read_metrics(run)}, separators=(",", ":")), encoding="utf-8"
        )
    runs.sort(key=lambda r: r["updated"], reverse=True)
    (out / "runs.json").write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")


def main() -> None:
    for name, rel in MODELS.items():
        export_model(name, ROOT / rel, DATA / "models")
        print(f"modèle {name} exporté")
    export_runs(DATA)
    print(f"entraînements exportés dans {DATA}")


if __name__ == "__main__":
    main()
