import random

import numpy as np
import pytest
import torch

from evaluation import ladder
from rl.model import PolicyValueNet, save_model


def test_bradley_terry_recovers_known_elo_gaps():
    true = np.array([0.0, 100.0, 300.0])
    rng = random.Random(0)
    W = np.zeros((3, 3))
    N = np.zeros((3, 3))
    for _ in range(20000):
        i, j = rng.sample(range(3), 2)
        p = 1 / (1 + 10 ** ((true[j] - true[i]) / 400))
        w = 1.0 if rng.random() < p else 0.0
        W[i, j] += w
        W[j, i] += 1 - w
        N[i, j] += 1
        N[j, i] += 1
    r = ladder.bradley_terry(W, N)
    assert r[1] - r[0] == pytest.approx(100, abs=20)
    assert r[2] - r[0] == pytest.approx(300, abs=20)


def test_tables_cover_combinations_and_focus():
    names = ["a", "b", "c", "d", "e"]
    assert len(ladder.tables_for(names, 4)) == 5
    assert all("e" in t for t in ladder.tables_for(names, 4, focus="e"))
    assert len(ladder.tables_for(names, 4, max_tables=2)) == 2
    with pytest.raises(ValueError):
        ladder.tables_for(names[:3], 4)


def test_ladder_end_to_end(tmp_path):
    model = tmp_path / "m.pt"
    torch.manual_seed(0)
    save_model(PolicyValueNet(hidden=16), model)
    for name, spec in [("random", "random"), ("smallest_gap", "smallest_gap"), ("counting", "counting"),
                       ("reseau", f"rl:{model}")]:
        ladder.add_player(name, spec, root=tmp_path)
    with pytest.raises(ValueError):
        ladder.add_player("counting", "random", root=tmp_path)
    games = ladder.play(mode="reduced", deals=6, target=30, root=tmp_path, log=lambda *a: None)
    assert len(games) == 6 * 4  # une table, 4 places tournantes
    more = ladder.play(mode="reduced", deals=4, target=30, root=tmp_path, log=lambda *a: None)
    assert min(g["deal"] for g in more) > max(g["deal"] for g in games)  # toujours de nouvelles donnes
    report = ladder.build_report(tmp_path, bootstrap=30)
    board = report["boards"][0]
    ratings = {r["name"]: r for r in board["ratings"]}
    assert ratings["counting"]["rating"] == pytest.approx(1000)
    assert ratings["counting"]["rating"] > ratings["random"]["rating"]
    assert all(r["low"] <= r["rating"] <= r["high"] for r in ratings.values())
    assert board["games"] == 40 and ratings["random"]["games"] == 40
    assert board["duels"]["counting"]["random"]["played"] == 40
    assert "Elo" in ladder.format_board(board)
