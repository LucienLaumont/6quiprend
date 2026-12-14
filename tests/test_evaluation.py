import pytest

from engine import Game, GameConfig
from evaluation import run_benchmark


def test_deals_do_not_depend_on_play():
    """Le format duplicate repose sur ce point : la graine fixe toutes les distributions."""
    a = Game(GameConfig(), seed=9)
    b = Game(GameConfig(), seed=9)
    a.submit_cards({p: a.hands[p][0] for p in range(4)})  # coups différents...
    b.submit_cards({p: b.hands[p][-1] for p in range(4)})
    assert a.rng.getstate() == b.rng.getstate()  # ... même suite de mélanges


def test_benchmark_metrics_are_consistent():
    r = run_benchmark("counting", "random", n_players=3, mode="reduced", deals=4, target=30, workers=1)
    assert r.games == 12 and len(r.records) == 12
    assert {rec.seat for rec in r.records} == {0, 1, 2}
    assert 0.0 <= r.win_rate.mean <= 1.0
    assert 1.0 <= r.rank.mean <= 3.0
    assert r.chance_win_rate == pytest.approx(1 / 3)
    # Les mêmes donnes sont rejouées à chaque siège.
    assert sorted(rec.deal for rec in r.records) == sorted([d for d in range(1_000_000, 1_000_004)] * 3)


def test_paired_comparison():
    from evaluation.compare import compare

    a = run_benchmark("counting", "random", n_players=3, mode="reduced", deals=6, target=30, workers=1)
    b = run_benchmark("random", "random", n_players=3, mode="reduced", deals=6, target=30, workers=1)
    c = compare(a, b)
    assert c.deals == 6
    assert c.win_diff.mean == pytest.approx(a.win_rate.mean - b.win_rate.mean)
    self_cmp = compare(a, a)
    assert self_cmp.win_diff.mean == 0 and self_cmp.heads_diff.mean == 0
    other = run_benchmark("counting", "random", n_players=4, mode="reduced", deals=2, target=30, workers=1)
    with pytest.raises(ValueError):
        compare(a, other)


def test_counting_beats_random_significantly():
    r = run_benchmark("counting", "random", n_players=4, mode="reduced", deals=20, workers=1)
    assert r.win_rate.mean > 0.5 and r.p_value < 0.01
    assert r.score_gap.mean < 0
