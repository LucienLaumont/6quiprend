import random

import pytest

from engine import (
    BULLHEADS,
    HAND_SIZE,
    DeckMode,
    Game,
    GameConfig,
    Phase,
    RoundEnded,
    RowTaken,
    bullheads,
    deck_cards,
)


def make_game(hands, rows, mode=DeckMode.FULL):
    """Partie dont on impose les mains et le plateau."""
    game = Game(GameConfig(n_players=len(hands), mode=mode), seed=0)
    game.hands = [sorted(h) for h in hands]
    game.rows = [list(r) for r in rows]
    game.seen = {c for r in rows for c in r}
    return game


def min_penalty_row(game, player, card):
    return min(range(len(game.rows)), key=game.row_penalty)


def random_card_choices(game, rng):
    return {p: rng.choice(game.hands[p]) for p in range(game.n_players)}


# --- Cartes et paquet ----------------------------------------------------------


@pytest.mark.parametrize(
    "card, expected",
    [(1, 1), (5, 2), (10, 3), (11, 5), (55, 7), (77, 5), (100, 3), (104, 1), (99, 5), (65, 2)],
)
def test_bullheads(card, expected):
    assert bullheads(card) == expected


def test_total_bullheads():
    assert sum(BULLHEADS) == 171


def test_bullheads_rejects_invalid_card():
    with pytest.raises(ValueError):
        bullheads(0)
    with pytest.raises(ValueError):
        bullheads(105)


@pytest.mark.parametrize("n_players, size", [(2, 24), (4, 44), (6, 64), (10, 104)])
def test_reduced_deck_size(n_players, size):
    assert deck_cards(DeckMode.REDUCED, n_players) == list(range(1, size + 1))


def test_full_deck_size():
    assert len(deck_cards(DeckMode.FULL, 4)) == 104


@pytest.mark.parametrize("n_players", [1, 11])
def test_invalid_player_count(n_players):
    with pytest.raises(ValueError):
        GameConfig(n_players=n_players)


# --- Distribution ---------------------------------------------------------------


@pytest.mark.parametrize("mode", list(DeckMode))
@pytest.mark.parametrize("n_players", [2, 4, 7, 10])
def test_deal(mode, n_players):
    game = Game(GameConfig(n_players=n_players, mode=mode), seed=42)
    dealt = [c for h in game.hands for c in h] + [r[0] for r in game.rows]
    assert all(len(h) == HAND_SIZE for h in game.hands)
    assert len(game.rows) == 4 and all(len(r) == 1 for r in game.rows)
    assert len(dealt) == len(set(dealt)) == 10 * n_players + 4
    assert set(dealt) <= game.deck
    if mode == DeckMode.REDUCED:
        assert set(dealt) == game.deck


def test_same_seed_same_deal():
    a = Game(GameConfig(), seed=7)
    b = Game(GameConfig(), seed=7)
    assert a.hands == b.hands and a.rows == b.rows


# --- Placement ------------------------------------------------------------------


def test_card_goes_to_closest_lower_row():
    game = make_game([[25], [45]], [[10], [20], [30], [40]])
    game.submit_cards({0: 25, 1: 45})
    assert game.rows == [[10], [20, 25], [30], [40, 45]]
    assert game.round_penalties == [0, 0]


def test_sixth_card_takes_row():
    game = make_game([[6], [90]], [[1, 2, 3, 4, 5], [20], [30], [40]])
    game.submit_cards({0: 6, 1: 90})
    assert game.rows[0] == [6]
    assert game.round_penalties[0] == 1 + 1 + 1 + 1 + 2
    taken = [e for e in game.events if isinstance(e, RowTaken)]
    assert taken[0].reason == "sixth" and taken[0].taken == (1, 2, 3, 4, 5)


def test_cards_resolved_in_ascending_order():
    # Le 5 complète la rangée, donc le 6 devient la 6e carte, même si le joueur 0 est listé en premier.
    game = make_game([[6], [5]], [[1, 2, 3, 4], [60], [70], [80]])
    game.submit_cards({0: 6, 1: 5})
    assert game.round_penalties == [1 + 1 + 1 + 1 + 2, 0]
    assert game.rows[0] == [6]


def test_lowest_card_requires_row_choice():
    game = make_game([[5], [7]], [[10], [20], [30], [40]])
    game.submit_cards({0: 5, 1: 7})
    assert game.phase == Phase.CHOOSE_ROW
    assert game.pending_choice == (0, 5)
    assert game.view(0).pending_card == 5
    assert game.view(1).pending_card is None

    game.choose_row(0, 2)
    assert game.round_penalties == [BULLHEADS[30], 0]
    # Le 7 se pose ensuite sur la nouvelle rangée commencée par le 5.
    assert game.rows == [[10], [20], [5, 7], [40]]
    assert game.phase == Phase.CHOOSE_CARDS


def test_two_lowest_cards_in_same_turn():
    game = make_game([[3], [2]], [[10], [20], [30], [40]])
    game.submit_cards({0: 3, 1: 2})
    assert game.pending_choice == (1, 2)
    game.choose_row(1, 0)
    # Le 3 se pose alors après le 2 : pas de choix pour le joueur 0.
    assert game.phase == Phase.CHOOSE_CARDS
    assert game.rows[0] == [2, 3]


# --- Coups invalides -----------------------------------------------------------


def test_invalid_moves():
    game = make_game([[5, 50], [7, 70]], [[10], [20], [30], [40]])
    with pytest.raises(ValueError):
        game.submit_cards({0: 99, 1: 7})
    with pytest.raises(ValueError):
        game.submit_cards({0: 5})
    game.submit_cards({0: 5, 1: 70})
    with pytest.raises(RuntimeError):
        game.submit_cards({0: 50, 1: 7})
    with pytest.raises(ValueError):
        game.choose_row(1, 0)
    with pytest.raises(ValueError):
        game.choose_row(0, 4)
    with pytest.raises(RuntimeError):
        game.next_round()


def test_failed_submit_does_not_change_state():
    game = make_game([[5, 50], [7, 70]], [[10], [20], [30], [40]])
    with pytest.raises(ValueError):
        game.submit_cards({0: 5, 1: 99})
    assert game.hands == [[5, 50], [7, 70]]


# --- Vue joueur -----------------------------------------------------------------


def test_view_reduced_mode_unseen_is_opponent_hands():
    game = Game(GameConfig(n_players=4, mode=DeckMode.REDUCED), seed=3)
    view = game.view(0)
    assert view.unseen == {c for p in (1, 2, 3) for c in game.hands[p]}


def test_view_full_mode_unseen_includes_undealt_cards():
    game = Game(GameConfig(n_players=4, mode=DeckMode.FULL), seed=3)
    view = game.view(0)
    opponents = {c for p in (1, 2, 3) for c in game.hands[p]}
    assert opponents < view.unseen
    assert len(view.unseen) == 104 - 10 - 4


def test_clone_is_independent():
    game = Game(GameConfig(), seed=1)
    copy = game.clone()
    copy.submit_cards({p: copy.hands[p][0] for p in range(copy.n_players)})
    assert game.turn == 0 and all(len(h) == HAND_SIZE for h in game.hands)


# --- Parties complètes ----------------------------------------------------------


@pytest.mark.parametrize("mode", list(DeckMode))
@pytest.mark.parametrize("n_players", [2, 4, 6, 10])
def test_random_full_games_keep_invariants(mode, n_players):
    rng = random.Random(n_players)
    for seed in range(20):
        game = Game(GameConfig(n_players=n_players, mode=mode), seed=seed)
        while True:
            assert game.phase == Phase.CHOOSE_CARDS
            game.play_turn(random_card_choices(game, rng), min_penalty_row)
            if game.phase in (Phase.ROUND_OVER, Phase.GAME_OVER):
                # Conservation : pénalités + cartes restant sur le plateau = cartes révélées.
                on_board = sum(BULLHEADS[c] for r in game.rows for c in r)
                assert sum(game.round_penalties) + on_board == sum(BULLHEADS[c] for c in game.seen)
                assert all(not h for h in game.hands)
                assert len(game.seen) == 10 * n_players + 4
                assert all(1 <= len(r) <= 5 for r in game.rows)
                if game.phase == Phase.GAME_OVER:
                    break
                game.next_round()
        assert max(game.scores) >= 66
        assert isinstance(game.events[-1], RoundEnded)
        assert game.winners() == [p for p, s in enumerate(game.scores) if s == min(game.scores)]


def test_total_penalties_is_continuous_across_rounds():
    rng = random.Random(5)
    game = Game(GameConfig(n_players=4), seed=5)
    previous = [0] * 4
    while game.phase != Phase.GAME_OVER:
        if game.phase == Phase.ROUND_OVER:
            assert game.total_penalties() == game.scores
            game.next_round()
        game.play_turn(random_card_choices(game, rng), min_penalty_row)
        totals = game.total_penalties()
        assert all(t >= p for t, p in zip(totals, previous))
        previous = totals
    assert previous == game.scores
    assert game.view(0).target_score == 66


def test_max_rounds_ends_game():
    rng = random.Random(0)
    game = Game(GameConfig(max_rounds=1), seed=0)
    for _ in range(HAND_SIZE):
        game.play_turn(random_card_choices(game, rng), min_penalty_row)
    assert game.phase == Phase.GAME_OVER
    assert game.scores == game.round_penalties
