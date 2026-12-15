"""L'évaluation par lots doit rendre les mêmes parties que `run_benchmark` sur les mêmes donnes."""

import pytest
import torch

from evaluation import run_benchmark
from rl.model import PolicyValueNet, save_model
from rl.sim_eval import benchmark_sim


@pytest.mark.parametrize("mode", ["reduced", "full"])
@pytest.mark.parametrize("opponent", ["counting", "smallest_gap"])
def test_same_games_as_reference_benchmark(tmp_path, mode, opponent):
    torch.manual_seed(0)
    model = PolicyValueNet(hidden=32)
    path = tmp_path / "m.pt"
    save_model(model, path)
    kwargs = dict(n_players=4, mode=mode, deals=4, target=40, seed=5_000_000)
    ref = run_benchmark(f"rl:{path.as_posix()}", opponent, workers=1, **kwargs)
    got = benchmark_sim(model, opponent, device="cpu", **kwargs)
    key = lambda r: (r.deal, r.seat)  # noqa: E731
    assert [(r.deal, r.seat, r.score, r.rounds, r.win) for r in sorted(got.records, key=key)] == [
        (r.deal, r.seat, r.score, r.rounds, r.win) for r in sorted(ref.records, key=key)
    ]
    assert got.win_rate.mean == pytest.approx(ref.win_rate.mean)
    assert got.score_gap.mean == pytest.approx(ref.score_gap.mean)
