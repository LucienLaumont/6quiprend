"""Collecte sur le simulateur par lots : mêmes récompenses, statistiques et lots PPO que `rollout.collect`."""

import math
import random

import pytest
import torch

from agents import CountingAgent, SmallestGapAgent
from rl.model import PolicyValueNet
from rl.ppo import PPOConfig, compute_gae, ppo_update
from rl.rollout import RolloutConfig, Trajectory
from rl.sim_rollout import build_batch_sim, collect_sim, gae_by_trajectory


def small_model(seed=0):
    torch.manual_seed(seed)
    return PolicyValueNet(hidden=32)


def test_gae_matches_reference_per_trajectory():
    rng = random.Random(0)
    trajs = [Trajectory(reward=[rng.choice([0.0, 0.0, -0.3, 0.5]) for _ in range(n)],
                        value=[rng.uniform(-1, 1) for _ in range(n)]) for n in (1, 5, 12, 3)]
    # Décisions entremêlées dans le temps, comme dans une collecte réelle.
    steps = [(k, i) for k, t in enumerate(trajs) for i in range(len(t.reward))]
    rng.shuffle(steps)
    steps.sort(key=lambda s: s[1])  # ordre chronologique : i-ème décision de chaque trajectoire
    traj = torch.tensor([10 * k for k, _ in steps])
    reward = torch.tensor([trajs[k].reward[i] for k, i in steps])
    value = torch.tensor([trajs[k].value[i] for k, i in steps])
    adv, ret, outcome = gae_by_trajectory(traj, reward, value, gamma=1.0, lam=0.8)
    for j, (k, i) in enumerate(steps):
        ref_adv, ref_ret = compute_gae(trajs[k], 1.0, 0.8)
        assert adv[j].item() == pytest.approx(ref_adv[i], abs=1e-5)
        assert ret[j].item() == pytest.approx(ref_ret[i], abs=1e-5)
        assert outcome[j].item() == pytest.approx(sum(trajs[k].reward[i:]), abs=1e-5)


@pytest.mark.parametrize("opponents", [[], [CountingAgent()], ["counting", "smallest_gap", "random"]])
def test_round_rewards_match_penalties(opponents):
    torch.manual_seed(1)
    cfg = RolloutConfig(games=40, players=(3, 5), episode="round", reward="absolute")
    roll, stats = collect_sim(small_model(), opponents, cfg, "cpu")
    n_traj = roll.traj.unique().numel()
    assert stats.learner_rounds == n_traj > 0
    assert roll.reward.sum().item() == pytest.approx(-stats.learner_penalty * cfg.reward_scale, abs=1e-4)
    assert stats.penalty_sixth + stats.penalty_lowest == stats.learner_penalty == sum(stats.penalty_by_turn)
    assert stats.takes_sixth + stats.takes_lowest > 0
    assert torch.bincount(roll.traj).max() <= 20 and torch.bincount(roll.traj)[roll.traj.unique()].min() >= 10
    assert stats.samples == len(roll)


def test_full_game_relative_rewards_match_final_scores():
    torch.manual_seed(2)
    cfg = RolloutConfig(games=24, players=(3, 4), episode="game", reward="relative", win_bonus=1.0, target_score=30)
    roll, stats = collect_sim(small_model(), [SmallestGapAgent(), "counting"], cfg, "cpu")
    assert stats.learner_games == roll.traj.unique().numel() > 0
    expected = -stats.score_gap * cfg.reward_scale + cfg.win_bonus * (stats.learner_wins - stats.chance_wins)
    assert roll.reward.sum().item() == pytest.approx(expected, abs=1e-3)
    assert stats.learner_rounds > stats.learner_games
    assert "train_win" in stats.as_dict()


def test_states_rebuild_the_observations_seen_during_collection():
    """Les décisions enregistrées redonnent exactement la politique et la valeur de la collecte."""
    torch.manual_seed(3)
    model = small_model(3)
    net_opponent = small_model(4)
    cfg = RolloutConfig(games=30, players=(4, 6), episode="game", target_score=25)
    roll, _ = collect_sim(model, [net_opponent, "counting"], cfg, "cpu")
    idx = torch.arange(len(roll))
    obs, mask = roll.states.encode(idx)
    assert mask[idx, roll.action].all()
    with torch.no_grad():
        logits, values = model(obs, mask)
    logp = torch.distributions.Categorical(logits=logits).log_prob(roll.action)
    assert torch.allclose(logp, roll.logp, atol=1e-5)
    assert torch.allclose(values, roll.value, atol=1e-5)
    assert (roll.action >= 104).any()  # des choix de rangée ont bien été enregistrés


def test_ppo_update_on_sim_batch():
    torch.manual_seed(4)
    model = small_model()
    roll, _ = collect_sim(model, ["counting"], RolloutConfig(games=16), "cpu")
    cfg = PPOConfig(minibatch=256, epochs=2)
    metrics = ppo_update(model, torch.optim.Adam(model.parameters(), lr=1e-3), build_batch_sim(roll, cfg), cfg)
    assert all(math.isfinite(v) for v in metrics.values())


def test_value_warmup_freezes_policy_on_sim_batch():
    torch.manual_seed(5)
    model = small_model()
    roll, _ = collect_sim(model, [], RolloutConfig(games=8), "cpu")
    cfg = PPOConfig(minibatch=128, epochs=2, value_only=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ppo_update(model, torch.optim.Adam(model.parameters(), lr=1e-2), build_batch_sim(roll, cfg), cfg)
    changed = {k for k, v in model.state_dict().items() if not torch.equal(before[k], v)}
    assert changed and all(k.startswith("value_head.") for k in changed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU absent")
def test_collect_on_gpu():
    torch.manual_seed(6)
    model = small_model().cuda()
    roll, stats = collect_sim(model, ["counting", small_model(7).cuda()], RolloutConfig(games=64), "cuda")
    assert roll.action.is_cuda and stats.learner_rounds > 0
    obs, mask = roll.states.encode(torch.arange(len(roll), device="cuda"))
    assert obs.is_cuda and mask[torch.arange(len(roll), device="cuda"), roll.action].all()
