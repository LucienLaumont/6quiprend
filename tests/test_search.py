import random

import torch

from agents import CountingAgent, make_agent
from arena import play_game
from engine import DeckMode, Game, GameConfig, Phase
from rl.model import PolicyValueNet, save_model
from rl.search import SearchAgent


def small_agent(**kwargs):
    torch.manual_seed(0)
    meta = {"episode": "game", "reward": "relative", "win_bonus": 1.0}
    return SearchAgent(PolicyValueNet(hidden=16), meta, **kwargs)


def test_from_state_builds_playable_game():
    rng = random.Random(0)
    src = Game(GameConfig(n_players=3), seed=1)
    src.submit_cards({p: src.hands[p][0] for p in range(3)})
    while src.phase == Phase.CHOOSE_ROW:
        src.choose_row(src.pending_choice[0], 0)
    g = Game.from_state(src.config, src.hands, src.rows, src.seen, src.scores, src.round_penalties, src.turn, seed=3)
    assert g.phase == Phase.CHOOSE_CARDS and g.turn == 1 and g.hands == src.hands
    while g.phase != Phase.GAME_OVER:
        if g.phase == Phase.ROUND_OVER:
            g.next_round()
        g.play_turn({p: rng.choice(g.hands[p]) for p in range(3)}, lambda gm, p, c: 0)


def test_determinization_is_consistent_with_view():
    agent = small_agent()
    for mode in DeckMode:
        view = Game(GameConfig(n_players=4, mode=mode), seed=2).view(1)
        g = agent._determinize(view, seed=0)
        assert g.hands[1] == list(view.hand)
        opp = [c for p in (0, 2, 3) for c in g.hands[p]]
        assert len(opp) == len(set(opp)) == 30 and set(opp) <= view.unseen
        if mode == DeckMode.REDUCED:
            assert set(opp) == view.unseen  # en mode réduit, les inconnues sont exactement les mains adverses


def test_analyze_ranks_legal_candidates_deterministically():
    view = Game(GameConfig(n_players=4), seed=6).view(0)
    a = small_agent(samples=6, top_k=3, horizon=2, seed=1).analyze(view)
    b = small_agent(samples=6, top_k=3, horizon=2, seed=1).analyze(view)
    assert [x.card for x in a] == [x.card for x in b]
    assert len(a) == 3 and {x.card for x in a} <= set(view.hand)
    assert all(a[i].value >= a[i + 1].value for i in range(len(a) - 1))


def test_search_agent_plays_full_game(tmp_path):
    path = tmp_path / "m.pt"
    torch.manual_seed(0)
    save_model(PolicyValueNet(hidden=16), path, args={"episode": "game", "reward": "relative", "win_bonus": 1.0})
    agent = make_agent(f"search:{path}?samples=4&top_k=2&horizon=2")
    assert isinstance(agent, SearchAgent) and agent.samples == 4 and agent.episode == "game"
    game = play_game(GameConfig(n_players=3, target_score=20), [agent, CountingAgent(), CountingAgent()], seed=0)
    assert game.phase == Phase.GAME_OVER


def test_margin_keeps_network_choice_unless_gain_is_clear():
    from rl.search import CardAnalysis

    network = CardAnalysis(card=10, prior=0.6, value=-1.0, heads=-10.0, std_err=0.2)
    noisy = CardAnalysis(card=20, prior=0.3, value=-0.9, heads=-9.0, std_err=0.2, gain=0.1, gain_err=0.2)
    clear = CardAnalysis(card=30, prior=0.1, value=-0.5, heads=-5.0, std_err=0.2, gain=0.5, gain_err=0.1)
    assert small_agent(margin=0).pick([noisy, network]) == 20
    assert small_agent(margin=1).pick([noisy, network]) == 10
    assert small_agent(margin=1).pick([clear, noisy, network]) == 30
    assert small_agent(margin=1).pick([network, noisy]) == 10


def test_analysis_reports_paired_gain():
    agent = small_agent(samples=8, top_k=3, horizon=2)
    view = Game(GameConfig(n_players=4), seed=5).view(0)
    analysis = agent.analyze(view)
    top = max(analysis, key=lambda a: a.prior)
    assert top.gain == 0.0 and top.gain_err == 0.0
    for a in analysis:
        assert abs(a.gain - (a.value - top.value)) < 1e-9


def _views_mid_round(n_players, mode, seed, turns):
    rng = random.Random(seed)
    g = Game(GameConfig(n_players=n_players, mode=mode), seed=seed)
    for _ in range(turns):
        g.play_turn({p: rng.choice(g.hands[p]) for p in range(n_players)}, lambda gm, p, c: 0)
    return g, [g.view(p) for p in range(n_players)]


def test_analyze_many_handles_mixed_decisions_deterministically():
    views = []
    for n, mode, seed, turns in [(4, DeckMode.REDUCED, 1, 0), (4, DeckMode.FULL, 2, 6), (3, DeckMode.FULL, 3, 8), (5, DeckMode.REDUCED, 4, 2)]:
        views += _views_mid_round(n, mode, seed, turns)[1]
    a = small_agent(samples=4, top_k=3, horizon=4, seed=2).analyze_many(views)
    b = small_agent(samples=4, top_k=3, horizon=4, seed=2).analyze_many(views)
    assert len(a) == len(views)
    for v, x, y in zip(views, a, b):
        assert [c.card for c in x] == [c.card for c in y]
        assert len(x) == min(3, len(v.hand)) and {c.card for c in x} <= set(v.hand)
    assert small_agent(samples=4, top_k=3).choose_cards(views[:4]) and all(
        c in v.hand for c, v in zip(small_agent(samples=4, top_k=3).choose_cards(views), views)
    )


def test_oracle_uses_true_hands_and_refuses_without_them():
    g, views = _views_mid_round(4, DeckMode.FULL, 5, 3)
    oracle = small_agent(samples=3, top_k=2, horizon=2, oracle=True)
    try:
        oracle.analyze(views[0])
        raise AssertionError("l'oracle doit refuser de jouer sans les vraies mains")
    except ValueError:
        pass
    oracle.true_hands = [list(h) for h in g.hands]
    assert oracle.analyze(views[0])


def test_lockstep_benchmark_matches_one_game_at_a_time():
    from evaluation import run_benchmark

    for mode in ("reduced", "full"):
        a = run_benchmark("counting", "smallest_gap", 4, mode, deals=6, seed=7, workers=1)
        b = run_benchmark("counting", "smallest_gap", 4, mode, deals=6, seed=7, lockstep=True)
        assert [(r.deal, r.seat, r.score, r.win) for r in a.records] == [(r.deal, r.seat, r.score, r.win) for r in b.records]


def test_lockstep_with_search_and_oracle(tmp_path):
    from evaluation import run_benchmark

    path = tmp_path / "m.pt"
    torch.manual_seed(0)
    save_model(PolicyValueNet(hidden=16), path, args={"episode": "game", "reward": "relative", "win_bonus": 1.0})
    for spec in (f"search:{path}?samples=3&top_k=2&horizon=2", f"search:{path}?samples=3&top_k=2&horizon=2&oracle=1"):
        r = run_benchmark(spec, "counting", 3, "full", deals=2, target=15, seed=0, lockstep=True)
        assert r.games == 6
