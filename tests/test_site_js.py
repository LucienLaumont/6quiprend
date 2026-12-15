"""Le site statique rejoue les règles, les joueurs et le réseau en JavaScript : ils doivent
donner exactement les mêmes résultats que la version Python (tests croisés via Node)."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from agents import CountingAgent, SmallestGapAgent
from agents.heuristic import cheapest_row
from engine import DeckMode, Game, GameConfig, Phase
from rl.encoding import ROW_ACTION, encode_batch
from rl.model import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node absent")


def run_js(task: dict, tmp_path: Path) -> dict:
    f = tmp_path / "task.json"
    f.write_text(json.dumps(task), encoding="utf-8")
    res = subprocess.run(["node", str(ROOT / "tests" / "js" / "harness.mjs"), str(f)], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def view_json(v) -> dict:
    return {
        "player": v.player, "n_players": v.n_players, "mode": v.mode.value, "deck": sorted(v.deck),
        "hand": list(v.hand), "rows": [list(r) for r in v.rows], "seen": sorted(v.seen), "scores": list(v.scores),
        "round_penalties": list(v.round_penalties), "turn": v.turn, "round_index": v.round_index,
        "phase": v.phase.value, "pending_card": v.pending_card, "target_score": v.target_score,
        "history": [[[list(r) for r in rows], list(cards)] for rows, cards in v.history],
    }


def event_json(e) -> dict:
    name = type(e).__name__
    if name == "CardsRevealed":
        return {"type": "revealed", "turn": e.turn, "cards": {str(p): c for p, c in e.cards.items()}}
    if name == "CardPlaced":
        return {"type": "placed", "player": e.player, "card": e.card, "row": e.row}
    if name == "RowTaken":
        return {"type": "taken", "player": e.player, "card": e.card, "row": e.row, "taken": list(e.taken),
                "penalty": e.penalty, "reason": e.reason}
    return {"type": "round_ended", "round_index": e.round_index, "penalties": list(e.penalties), "scores": list(e.scores)}


def sample_games(n_games=30, seed=0):
    """Parties jouées au hasard : manches (état initial + choix) et vues rencontrées."""
    rng = random.Random(seed)
    rounds, views = [], []
    for k in range(n_games):
        n = rng.choice([2, 3, 4, 5, 6])
        mode = rng.choice(list(DeckMode))
        g = Game(GameConfig(n_players=n, mode=mode, target_score=rng.choice([30, 66])), seed=k)
        while g.phase != Phase.GAME_OVER:
            if g.phase == Phase.ROUND_OVER:
                g.next_round()
            start = len(g.events)
            r = {"config": {"n_players": n, "mode": mode.value, "target_score": g.config.target_score},
                 "hands": [list(h) for h in g.hands], "rows": [list(x) for x in g.rows], "seen": sorted(g.seen),
                 "scores": list(g.scores), "round_penalties": list(g.round_penalties), "turn": g.turn,
                 "round_index": g.round_index, "turns": [], "row_choices": []}
            while g.phase == Phase.CHOOSE_CARDS:
                for p in range(n):
                    views.append(g.view(p))
                choices = {p: rng.choice(g.hands[p]) for p in range(n)}
                r["turns"].append([choices[p] for p in range(n)])
                g.submit_cards(choices)
                while g.phase == Phase.CHOOSE_ROW:
                    p, _ = g.pending_choice
                    views.append(g.view(p))
                    row = rng.randrange(4)
                    r["row_choices"].append(row)
                    g.choose_row(p, row)
            r["expected"] = {"events": [event_json(e) for e in g.events[start:]], "scores": list(g.scores),
                             "phase": g.phase.value}
            rounds.append(r)
    return rounds, views


def test_engine_matches_python(tmp_path):
    rounds, _ = sample_games()
    out = run_js({"rounds": rounds}, tmp_path)["rounds"]
    assert len(out) == len(rounds) > 50
    for r, js in zip(rounds, out):
        assert js["events"] == r["expected"]["events"]
        assert js["scores"] == r["expected"]["scores"] and js["phase"] == r["expected"]["phase"]


def test_reference_players_match_python(tmp_path):
    _, views = sample_games(seed=1)
    views = views[::3]
    out = run_js({"views": [view_json(v) for v in views]}, tmp_path)["agents"]
    counting, gap = CountingAgent(), SmallestGapAgent()
    for v, js in zip(views, out):
        if v.pending_card is not None:
            assert js["row"] == cheapest_row(v)
            continue
        assert js["counting"] == counting.choose_card(v)
        assert js["smallest_gap"] == gap.choose_card(v)
        for c, cost in counting.card_costs(v).items():
            assert js["costs"][str(c)] == pytest.approx(cost, abs=1e-12)


@pytest.mark.parametrize("name", ["cards-v2", "victoire-v3"])
def test_network_matches_pytorch(tmp_path, name):
    model_path = ROOT / "pages" / "data" / "models" / name
    if not model_path.with_suffix(".bin").is_file():
        pytest.skip("poids non exportés (python -m pages.export)")
    _, views = sample_games(n_games=12, seed=2)
    views = views[::2]
    out = run_js({"views": [view_json(v) for v in views], "model": str(model_path)}, tmp_path)["net"]
    model, _ = load_checkpoint(ROOT / "checkpoints" / name / "best.pt") if (ROOT / "checkpoints" / name).is_dir() else (None, None)
    if model is None:
        pytest.skip("modèle PyTorch absent")
    obs, mask, _ = encode_batch(views)
    with torch.no_grad():
        logits, values = model(torch.from_numpy(obs), torch.from_numpy(mask))
    logits = logits.numpy()
    for i, (v, js) in enumerate(zip(views, out)):
        if v.pending_card is None:  # en choix de rangée, PyTorch masque les cartes
            for c in v.hand:
                assert js["cards"][str(c)] == pytest.approx(float(logits[i, c - 1]), abs=1e-4)
        else:
            assert np.allclose(js["rows"], logits[i, ROW_ACTION:], atol=1e-4)
        assert js["value"] == pytest.approx(float(values[i]), abs=1e-4)
