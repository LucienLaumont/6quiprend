import pytest

from agents import AGENT_NAMES, CountingAgent, SmallestGapAgent, make_agent
from arena import play_game, run_tournament
from engine import DeckMode, Game, GameConfig, Phase


def view_with(hands, rows):
    game = Game(GameConfig(n_players=len(hands), mode=DeckMode.FULL), seed=0)
    game.hands = [sorted(h) for h in hands]
    game.rows = [list(r) for r in rows]
    game.seen = {c for r in rows for c in r}
    return game.view(0)


@pytest.mark.parametrize("name", AGENT_NAMES)
@pytest.mark.parametrize("mode", list(DeckMode))
def test_agents_play_legal_full_games(name, mode):
    config = GameConfig(n_players=5, mode=mode)
    agents = [make_agent(name, seed=i) for i in range(5)]
    for seed in range(5):
        game = play_game(config, agents, seed=seed)
        assert game.phase == Phase.GAME_OVER


def test_unknown_agent():
    with pytest.raises(ValueError):
        make_agent("nope")


def test_smallest_gap_prefers_closest_card():
    view = view_with([[23, 41, 90], [1, 2, 3]], [[10], [20], [30], [40]])
    assert SmallestGapAgent().choose_card(view) == 41


def test_smallest_gap_avoids_sixth_card():
    view = view_with([[6, 25], [1, 2, 3]], [[1, 2, 3, 4, 5], [20], [30], [40]])
    assert SmallestGapAgent().choose_card(view) == 25


def test_counting_sixth_card_costs_row_penalty():
    view = view_with([[6, 25], [1, 2, 3]], [[1, 2, 3, 4, 5], [20], [30], [40]])
    costs = CountingAgent().card_costs(view)
    assert costs[6] == pytest.approx(6.0)
    assert CountingAgent().choose_card(view) == 25


def test_counting_takes_cheapest_row():
    view = view_with([[1, 50], [2, 3]], [[10, 55], [20], [30], [40]])
    assert CountingAgent().choose_row(view) == 1


def test_counting_beats_random():
    config = GameConfig(n_players=4, mode=DeckMode.REDUCED)
    agents = [CountingAgent()] + [make_agent("random", seed=i) for i in range(3)]
    stats = run_tournament(config, agents, n_games=50, seed=0)
    assert stats[0].mean < min(s.mean for s in stats[1:])
    assert stats[0].games == 50 and len(stats[0].round_penalties) > 0
