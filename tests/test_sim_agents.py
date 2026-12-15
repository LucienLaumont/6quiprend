"""Les joueurs par lots doivent décider exactement comme les joueurs de référence."""

import pytest
import torch

from agents import CountingAgent, SmallestGapAgent
from engine import HAND_SIZE, DeckMode
from rl.sim import Sim
from rl.sim_agents import SimCounting, SimRandom, SimSmallestGap, sim_actor


def _situations(mode, n_players, n_games=24, seed=0):
    """Parcourt des parties jouées au hasard ; rend (sim, parties) à chaque tour, avant de jouer."""
    gen = torch.Generator().manual_seed(seed)
    sim = Sim(n_games, n_players, mode, target_score=10_000, generator=gen)
    rnd = SimRandom(gen)
    games = torch.arange(n_games)
    for _ in range(2):  # deux manches : scores non nuls à la seconde
        for _ in range(HAND_SIZE):
            yield sim, games
            gs = games.repeat_interleave(n_players)
            ps = torch.arange(n_players).repeat(n_games)
            cards = rnd.cards(sim, gs, ps).view(n_games, n_players)
            sim.play(cards, games, lambda g, p, c: rnd.rows(sim, g, p, c))
        sim.deal(games)


@pytest.mark.parametrize("mode", [DeckMode.REDUCED, DeckMode.FULL])
@pytest.mark.parametrize("n_players", [3, 4, 6])
@pytest.mark.parametrize("pair", ["counting", "smallest_gap"])
def test_card_choices_match_reference(mode, n_players, pair):
    batch, ref = (SimCounting(), CountingAgent()) if pair == "counting" else (SimSmallestGap(), SmallestGapAgent())
    checked = 0
    for sim, games in _situations(mode, n_players, seed=n_players):
        gs = games.repeat_interleave(n_players)
        ps = torch.arange(n_players).repeat(games.numel())
        got = batch.cards(sim, gs, ps).tolist()
        for g, p, c in zip(gs.tolist(), ps.tolist(), got):
            view = sim.view(g, p)
            assert c == ref.choose_card(view), (g, p, view)
            if pair == "counting":
                costs = ref.card_costs(view)
                mine = batch.card_costs(sim, torch.tensor([g]), torch.tensor([p]))[0]
                for card, cost in costs.items():
                    assert mine[card - 1].item() == pytest.approx(cost, rel=1e-12, abs=1e-12)
            checked += 1
    assert checked == 2 * HAND_SIZE * 24 * n_players


@pytest.mark.parametrize("mode", [DeckMode.REDUCED, DeckMode.FULL])
def test_row_choices_match_reference(mode):
    """Choix de rangée, ex æquo compris : même place dans le moteur que `cheapest_row`."""
    ref = CountingAgent()
    checked = 0
    for sim, games in _situations(mode, 4, seed=11):
        for g in games.tolist():
            view = sim.view(g, 0)
            got = SimCounting().rows(sim, torch.tensor([g]), torch.tensor([0]), torch.tensor([1]))
            assert int(sim.slot[g, got[0]]) == ref.choose_row(view)
            checked += 1
    assert checked > 0


def test_random_plays_legal_cards():
    sim = Sim(100, 5, DeckMode.FULL, generator=torch.Generator().manual_seed(1))
    gs = torch.arange(100).repeat_interleave(5)
    ps = torch.arange(5).repeat(100)
    cards = SimRandom().cards(sim, gs, ps)
    assert sim.hand[gs, ps, cards].all()
    assert set(SimRandom().rows(sim, gs, ps, cards).tolist()) <= {0, 1, 2, 3}


def test_sim_actor_by_name_and_object():
    assert isinstance(sim_actor("counting"), SimCounting)
    assert isinstance(sim_actor(SmallestGapAgent()), SimSmallestGap)
    with pytest.raises(ValueError):
        sim_actor("inconnu")
