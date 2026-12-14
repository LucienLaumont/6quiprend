import math
import random

import numpy as np
import pytest
import torch

from agents import CountingAgent, make_agent
from arena import play_game
from engine import DeckMode, Game, GameConfig, Phase
from rl.agent import RLAgent
from rl.encoding import (
    CARD_FEATURES,
    CARDS_OFFSET,
    N_ACTIONS,
    OBS_SIZE,
    ROW_ACTION,
    ROWS_OFFSET,
    decode,
    encode,
    row_order,
)
from rl.model import PolicyValueNet, load_model, save_model
from rl.ppo import PPOConfig, build_batch, compute_gae, ppo_update
from rl.rollout import RolloutConfig, Trajectory, collect


def small_model():
    torch.manual_seed(0)
    return PolicyValueNet(hidden=32)


def card_features(obs):
    return obs[CARDS_OFFSET:ROWS_OFFSET].reshape(104, CARD_FEATURES)


def test_encode_card_decision():
    game = Game(GameConfig(n_players=4, mode=DeckMode.FULL), seed=1)
    view = game.view(2)
    obs, mask, order = encode(view)
    assert obs.shape == (OBS_SIZE,) and mask.shape == (N_ACTIONS,)
    legal = {decode(a, order)[1] for a in np.flatnonzero(mask)}
    assert legal == set(view.hand)
    assert not mask[ROW_ACTION:].any()
    cards = card_features(obs)
    assert set(np.flatnonzero(cards[:, 0]) + 1) == set(view.hand)
    assert cards[:, 2].sum() == len(view.unseen)


def test_card_features_follow_rules():
    game = Game(GameConfig(n_players=2, mode=DeckMode.FULL), seed=0)
    game.hands = [[5, 25, 45], [70, 80, 90]]
    game.rows = [[30], [40, 41, 42, 43, 44], [10], [20]]
    game.seen = {30, 40, 41, 42, 43, 44, 10, 20}
    cards = card_features(encode(game.view(0))[0])
    # 5 est plus basse que toutes les rangées : coût = rangée la moins chère (10, 20 ou 30 : 3 têtes).
    assert cards[4, 5] == 1 and cards[4, 18] == pytest.approx(0.3)
    # 25 arrive sur la rangée qui finit par 20 (2e rangée canonique), 1 carte, écart 5.
    assert cards[24, 5] == 0 and cards[24, 6] == 1 and cards[24, 17] == pytest.approx(0.5)
    assert cards[24, 12] == pytest.approx(5 / 104)
    # Cartes inconnues entre 20 et 25 : 21, 22, 23, 24.
    assert cards[24, 14] == pytest.approx(0.4)
    # 45 serait la 6e carte de la rangée 40-44.
    assert cards[44, 10] == 1 and cards[44, 11] == pytest.approx((3 + 5 + 1 + 1 + 1) / 10)


def test_encode_row_decision_maps_to_engine_rows():
    game = Game(GameConfig(n_players=2), seed=0)
    game.hands = [[5], [7]]
    game.rows = [[40], [10], [30], [20]]
    game.seen = {40, 10, 30, 20}
    game.submit_cards({0: 5, 1: 7})
    view = game.view(0)
    obs, mask, order = encode(view)
    assert mask[ROW_ACTION:].all() and mask[:ROW_ACTION].sum() == 0
    assert order == row_order(view.rows) == [1, 3, 2, 0]
    # L'action « première rangée canonique » désigne la rangée du moteur qui finit par 10.
    assert decode(ROW_ACTION, order) == ("row", 1)


def test_gae_without_discount_sums_rewards():
    t = Trajectory(reward=[0.0, -0.5, 0.0, -0.2], value=[0.0, 0.0, 0.0, 0.0])
    adv, ret = compute_gae(t, gamma=1.0, lam=1.0)
    assert ret.tolist() == pytest.approx([-0.7, -0.7, -0.2, -0.2])


@pytest.mark.parametrize("opponents", [[], [CountingAgent()]])
def test_collect_rewards_match_penalties(opponents):
    model = small_model()
    cfg = RolloutConfig(games=16, players=(3, 5))
    trajs, stats = collect(model, opponents, cfg, random.Random(0), "cpu")
    assert stats.learner_rounds == len(trajs) > 0
    total_reward = sum(sum(t.reward) for t in trajs)
    assert total_reward == pytest.approx(-stats.learner_penalty * cfg.reward_scale)
    for t in trajs:
        assert 10 <= len(t.action)  # 10 cartes + éventuels choix de rangée
        assert all(m[a] for m, a in zip(t.mask, t.action))


def test_ppo_update_runs():
    model = small_model()
    trajs, _ = collect(model, [], RolloutConfig(games=8), random.Random(1), "cpu")
    cfg = PPOConfig(minibatch=64, epochs=2)
    batch = build_batch(trajs, cfg, "cpu")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = ppo_update(model, opt, batch, cfg)
    assert all(math.isfinite(v) for v in metrics.values())


def test_rl_agent_plays_and_reloads(tmp_path):
    model = small_model()
    path = tmp_path / "model.pt"
    save_model(model, path)
    agent = RLAgent(load_model(path))
    game = play_game(GameConfig(n_players=4), [agent, CountingAgent(), CountingAgent(), CountingAgent()], seed=3)
    assert game.phase == Phase.GAME_OVER

    view = Game(GameConfig(), seed=5).view(0)
    probs = agent.action_probs(view)
    assert set(probs) == set(view.hand) and sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
    assert all(type(c) is int for c in probs)  # sérialisable en JSON par le serveur

    loaded = make_agent(f"rl:{path}")
    assert loaded.choose_card(view) == agent.choose_card(view)
