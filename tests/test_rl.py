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
    encode_batch,
    encode_reference,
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


def test_full_game_relative_rewards_match_final_scores():
    model = small_model()
    cfg = RolloutConfig(games=6, players=(3, 4), episode="game", reward="relative", win_bonus=1.0, target_score=30)
    trajs, stats = collect(model, [CountingAgent()], cfg, random.Random(2), "cpu")
    assert stats.learner_games == len(trajs) > 0
    assert 0.0 <= stats.learner_wins <= stats.learner_games
    # Somme des récompenses = -(écart de score final) × échelle + bonus de victoire centré.
    expected = -stats.score_gap * cfg.reward_scale + cfg.win_bonus * (stats.learner_wins - stats.chance_wins)
    assert sum(sum(t.reward) for t in trajs) == pytest.approx(expected, abs=1e-6)
    assert stats.learner_rounds >= stats.learner_games  # plusieurs manches par partie
    assert "train_win" in stats.as_dict()


def test_legacy_model_loads_with_identical_decisions(tmp_path):
    from rl.encoding import GAME_FEATURES

    model = small_model()
    with torch.no_grad():
        model.global_net[0].weight[:, -GAME_FEATURES:] = 0.0
    state = {k: v.clone() for k, v in model.state_dict().items()}
    state["global_net.0.weight"] = state["global_net.0.weight"][:, :-GAME_FEATURES]  # ancien format
    torch.save({"config": model.config, "state_dict": state}, tmp_path / "old.pt")
    loaded = load_model(tmp_path / "old.pt")
    obs, mask, _ = encode(Game(GameConfig(), seed=4).view(1))
    o, m = torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]
    model.eval()
    assert torch.allclose(model(o, m)[0], loaded(o, m)[0])


def _reference_forward(model, obs, mask):
    """Calcul d'origine : les 104 cartes passent dans le réseau."""
    from rl.encoding import GLOBAL_FEATURES, ROW_FEATURES

    b = obs.shape[0]
    g = model.global_net(obs[:, :GLOBAL_FEATURES])
    cards = obs[:, CARDS_OFFSET:ROWS_OFFSET].view(b, 104, CARD_FEATURES)
    rows = obs[:, ROWS_OFFSET:].view(b, 4, ROW_FEATURES)
    hc = model.card_embed(torch.cat([cards, g[:, None].expand(-1, 104, -1)], -1))
    in_hand = cards[..., :1]
    ctx = torch.cat([(hc * in_hand).sum(1) / in_hand.sum(1).clamp(min=1.0), g], -1)
    cl = model.card_head(torch.cat([hc, ctx[:, None].expand(-1, 104, -1)], -1)).squeeze(-1)
    hr = model.row_embed(torch.cat([rows, g[:, None].expand(-1, 4, -1)], -1))
    rl_ = model.row_head(torch.cat([hr, ctx[:, None].expand(-1, 4, -1)], -1)).squeeze(-1)
    return torch.cat([cl, rl_], -1).masked_fill(~mask, -1e9), model.value_head(ctx).squeeze(-1)


def test_fast_forward_matches_reference():
    model = small_model().eval()
    views = []
    for seed in range(6):
        game = Game(GameConfig(n_players=4), seed=seed)
        rng = random.Random(seed)
        for _ in range(seed):  # mains de tailles différentes dans le même lot
            game.play_turn({p: rng.choice(game.hands[p]) for p in range(4)}, lambda g, p, c: 0)
        views.append(game.view(seed % 4))
    lowest = Game(GameConfig(n_players=2), seed=0)
    lowest.hands, lowest.rows, lowest.seen = [[5, 60], [7, 70]], [[10], [20], [30], [40]], {10, 20, 30, 40}
    lowest.submit_cards({0: 5, 1: 70})
    views.append(lowest.view(0))  # décision de rangée
    enc = [encode(v) for v in views]
    obs = torch.from_numpy(np.stack([e[0] for e in enc]))
    mask = torch.from_numpy(np.stack([e[1] for e in enc]))
    with torch.no_grad():
        logits, value = model(obs, mask)
        ref_logits, ref_value = _reference_forward(model, obs, mask)
    assert torch.allclose(value, ref_value, atol=1e-5)
    assert torch.allclose(torch.softmax(logits, -1), torch.softmax(ref_logits, -1), atol=1e-5)


def test_value_warmup_freezes_policy():
    model = small_model()
    trajs, _ = collect(model, [], RolloutConfig(games=4), random.Random(3), "cpu")
    cfg = PPOConfig(minibatch=64, epochs=2, value_only=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ppo_update(model, torch.optim.Adam(model.parameters(), lr=1e-2), build_batch(trajs, cfg, "cpu"), cfg)
    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("value_head.") for k in changed)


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


def _collect_views(seed: int, n_players: int, mode: DeckMode, limit: int = 400):
    """Vues réelles variées : tous les joueurs, plusieurs manches, choix de rangée compris."""
    rng = random.Random(seed)
    game = Game(GameConfig(n_players=n_players, mode=mode), seed=seed)
    views = []
    while game.phase != Phase.GAME_OVER and len(views) < limit:
        if game.phase == Phase.ROUND_OVER:
            game.next_round()
        elif game.phase == Phase.CHOOSE_ROW:
            player = game.pending_choice[0]
            views.append(game.view(player))
            game.choose_row(player, rng.randrange(4))
        else:
            views.extend(game.view(p) for p in range(n_players))
            game.submit_cards({p: rng.choice(game.hands[p]) for p in range(n_players)})
    return views


@pytest.mark.parametrize("mode", list(DeckMode))
@pytest.mark.parametrize("n_players", [2, 4, 7, 10])
def test_encode_batch_matches_reference(mode, n_players):
    views = _collect_views(n_players, n_players, mode)
    assert any(v.pending_card is not None for v in views) or n_players == 2
    obs, mask, orders = encode_batch(views)
    assert obs.shape == (len(views), OBS_SIZE) and obs.dtype == np.float32
    for i, view in enumerate(views):
        ref_obs, ref_mask, ref_order = encode_reference(view)
        np.testing.assert_allclose(obs[i], ref_obs, rtol=0, atol=1e-6)
        assert (mask[i] == ref_mask).all()
        assert orders[i] == ref_order
    single = encode(views[-1])
    np.testing.assert_allclose(single[0], obs[-1], atol=1e-6)
