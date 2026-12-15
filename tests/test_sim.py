"""Le simulateur par lots doit suivre exactement les règles et l'encodage de référence."""

import random

import numpy as np
import pytest
import torch

from engine import HAND_SIZE, DeckMode, Game, GameConfig, Phase
from rl.encoding import encode_batch
from rl.sim import C, Sim, engine_shuffle_keys


def _load(sim: Sim, games: list[Game]) -> None:
    """Recopie l'état (début de manche) des parties de référence dans le simulateur."""
    for b, g in enumerate(games):
        sim.hand[b] = False
        for p, h in enumerate(g.hands):
            sim.hand[b, p, h] = True
        sim.seen[b] = False
        sim.seen[b, list(g.seen)] = True
        order = sorted(range(len(g.rows)), key=lambda i: g.rows[i][-1])
        sim.rows[b] = 0
        for j, i in enumerate(order):
            r = g.rows[i]
            sim.rows[b, j, : len(r)] = torch.tensor(r)
            sim.rlen[b, j] = len(r)
            sim.slot[b, j] = i
        sim.scores[b] = torch.tensor(g.scores)
        sim.rpen[b] = torch.tensor(g.round_penalties)
        sim.turn[b] = g.turn
        sim.round_index[b] = g.round_index
        sim.round_over[b] = False


def _same_view(a, b) -> None:
    assert a.hand == b.hand and a.seen == b.seen and a.deck == b.deck
    assert a.rows == b.rows  # même ordre que le moteur (places suivies par `slot`)
    assert a.scores == b.scores and a.turn == b.turn and a.round_index == b.round_index
    if a.phase not in (Phase.ROUND_OVER, Phase.GAME_OVER):
        assert a.round_penalties == b.round_penalties


@pytest.mark.parametrize("mode", [DeckMode.REDUCED, DeckMode.FULL])
@pytest.mark.parametrize("n_players", [2, 4, 6])
def test_full_games_match_reference_engine(mode, n_players):
    rng = random.Random(n_players)
    B = 24
    config = GameConfig(n_players=n_players, mode=mode, target_score=66)
    games = [Game(config, seed=1000 + b) for b in range(B)]
    sim = Sim(B, n_players, mode, target_score=66, deal=False)
    _load(sim, games)
    checked_obs = 0
    while not all(g.phase == Phase.GAME_OVER for g in games):
        active = [b for b, g in enumerate(games) if g.phase == Phase.CHOOSE_CARDS]
        cards = {b: {p: rng.choice(games[b].hands[p]) for p in range(n_players)} for b in active}
        chosen_end: dict[tuple[int, int], int] = {}

        def chooser(gs, ps, cs):
            out = []
            for g, p, c in zip(gs.tolist(), ps.tolist(), cs.tolist()):
                obs, mask = sim.encode(torch.tensor([g]), torch.tensor([p]), torch.tensor([c]))
                ref_obs, ref_mask, _ = encode_batch([sim.view(g, p, pending=c)])
                np.testing.assert_allclose(obs.numpy(), ref_obs, atol=1e-6)
                assert (mask.numpy() == ref_mask).all()
                r = rng.randrange(4)
                chosen_end[(g, p)] = int(sim.ends(torch.tensor([g]))[0, r])
                out.append(r)
            return torch.tensor(out)

        idx = torch.tensor(active)
        sim.play(torch.tensor([[cards[b][p] for p in range(n_players)] for b in active]), idx, chooser)
        for b in active:
            g = games[b]
            g.submit_cards(cards[b])
            while g.phase == Phase.CHOOSE_ROW:
                p, _ = g.pending_choice
                end = chosen_end[(b, p)]
                g.choose_row(p, next(i for i, r in enumerate(g.rows) if r[-1] == end))
            for p in range(n_players):
                _same_view(sim.view(b, p), g.view(p))
            assert bool(sim.game_over[b]) == (g.phase == Phase.GAME_OVER)
            assert bool(sim.round_over[b]) == (g.phase == Phase.ROUND_OVER)
        # Encodage hors choix de rangée, sur toutes les vues en cours.
        live = [b for b in active if games[b].phase == Phase.CHOOSE_CARDS]
        if live:
            gs = torch.tensor([b for b in live for _ in range(n_players)])
            ps = torch.tensor([p for _ in live for p in range(n_players)])
            obs, mask = sim.encode(gs, ps)
            ref_obs, ref_mask, _ = encode_batch([games[b].view(p) for b in live for p in range(n_players)])
            np.testing.assert_allclose(obs.numpy(), ref_obs, atol=1e-6)
            assert (mask.numpy() == ref_mask).all()
            checked_obs += len(gs)
        # Nouvelle manche : même distribution dans les deux moteurs.
        for b, g in enumerate(games):
            if g.phase == Phase.ROUND_OVER:
                g.next_round()
                _load_one = [g]
                sub = Sim(1, n_players, mode, deal=False)
                _load(sub, _load_one)
                for name in ("hand", "seen", "rows", "rlen", "slot", "scores", "rpen", "turn", "round_index", "round_over"):
                    getattr(sim, name)[b] = getattr(sub, name)[0]
    assert checked_obs > 0
    for b, g in enumerate(games):
        assert sim.scores[b].tolist() == g.scores
        assert sim.winners_share(0)[b].item() == pytest.approx((1 / len(g.winners())) if 0 in g.winners() else 0.0)


@pytest.mark.parametrize("mode", [DeckMode.REDUCED, DeckMode.FULL])
def test_engine_shuffle_keys_reproduce_engine_rounds(mode):
    config = GameConfig(n_players=4, mode=mode, target_score=500)
    game = Game(config, seed=77)
    rng = random.Random(77)
    sim = Sim(1, 4, mode, deal=False)
    for _ in range(3):
        sim.deal(torch.tensor([0]), engine_shuffle_keys(rng, mode, 4)[None])
        for p in range(4):
            _same_view(sim.view(0, p), game.view(p))
        while game.phase == Phase.CHOOSE_CARDS:  # termine la manche pour passer à la suivante
            game.play_turn({p: game.hands[p][0] for p in range(4)}, lambda g, p, c: 0)
        game.next_round()
        sim.scores[0] = torch.tensor(game.scores)
        sim.round_index[0] = game.round_index - 1


def test_deal_is_a_valid_round():
    gen = torch.Generator().manual_seed(0)
    for mode in DeckMode:
        sim = Sim(50, 4, mode, generator=gen)
        counts = sim.hand.sum(2)
        assert (counts == HAND_SIZE).all()
        used = sim.hand.sum(1).long() + sim.seen.long()
        assert used.max() == 1  # aucune carte en double
        assert ((used > 0) <= sim.deck).all()
        assert (sim.rlen == 1).all()
        ends = sim.ends()
        assert (ends[:, 1:] > ends[:, :-1]).all()
        assert (sim.round_index == 0).all()


def test_shared_keys_give_identical_deals():
    sim = Sim(4, 4, DeckMode.FULL, deal=False)
    keys = torch.rand(1, C).expand(4, C)
    sim.deal(torch.arange(4), keys)
    assert (sim.hand == sim.hand[0]).all() and (sim.rows == sim.rows[0]).all()


def test_from_view_and_illegal_card():
    g = Game(GameConfig(n_players=3), seed=3)
    view = g.view(0)
    hands = torch.tensor([g.hands]).expand(2, -1, -1)
    sim = Sim.from_view(view, hands)
    _same_view(sim.view(1, 0), view)
    bad = torch.tensor([[g.hands[1][0], g.hands[1][1], g.hands[2][0]]])
    with pytest.raises(ValueError):
        sim.play(bad, torch.tensor([0]), lambda *a: torch.zeros(1, dtype=torch.long))
