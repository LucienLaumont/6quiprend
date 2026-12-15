"""PPO (Proximal Policy Optimization) avec masquage des actions illégales.

1. On calcule l'avantage de chaque décision par GAE : « cette décision a-t-elle mené
   à moins de pénalités que ce que le réseau prévoyait ? ».
2. On augmente la probabilité des décisions à avantage positif, en limitant
   l'écart avec l'ancienne politique (clip) pour garder un apprentissage stable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .model import PolicyValueNet
from .rollout import Trajectory


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 1.0  # manche courte : on ne déprécie pas les pénalités futures
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 2048
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03  # arrêt anticipé si la politique bouge trop
    value_only: bool = False  # échauffement : seule la tête valeur apprend (politique figée)


def compute_gae(traj: Trajectory, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    rewards = np.asarray(traj.reward, dtype=np.float32)
    values = np.asarray(traj.value, dtype=np.float32)
    adv = np.zeros_like(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(rewards) else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    return adv, adv + values


def build_batch(trajs: list[Trajectory], cfg: PPOConfig, device) -> dict[str, torch.Tensor]:
    advs, rets = zip(*(compute_gae(t, cfg.gamma, cfg.lam) for t in trajs))
    obs = np.concatenate([np.stack(t.obs) for t in trajs])
    mask = np.concatenate([np.stack(t.mask) for t in trajs])
    action = np.concatenate([t.action for t in trajs])
    logp = np.concatenate([t.logp for t in trajs])
    value = np.concatenate([t.value for t in trajs])
    # Retour réellement obtenu (sans estimation) : sert à juger la tête valeur.
    outcome = np.concatenate([np.cumsum(np.asarray(t.reward, np.float64)[::-1])[::-1] for t in trajs])
    return {
        "obs": torch.from_numpy(obs).to(device),
        "mask": torch.from_numpy(mask).to(device),
        "action": torch.from_numpy(action).long().to(device),
        "logp": torch.from_numpy(logp).float().to(device),
        "adv": torch.from_numpy(np.concatenate(advs)).to(device),
        "ret": torch.from_numpy(np.concatenate(rets)).to(device),
        "value": torch.from_numpy(value).float().to(device),
        "outcome": torch.from_numpy(outcome).float().to(device),
    }


def explained_variance(pred: torch.Tensor, target: torch.Tensor) -> float:
    """1 = la tête valeur prédit parfaitement le retour, 0 = pas mieux qu'une constante."""
    var = target.var()
    if var.item() < 1e-12:
        return float("nan")
    return float(1.0 - (target - pred).var() / var)


def _inputs(batch: dict, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Observations et masques d'un mini-lot : stockés (`build_batch`) ou reconstruits (`build_batch_sim`)."""
    if "states" in batch:
        return batch["states"].encode(idx)
    return batch["obs"][idx], batch["mask"][idx]


def ppo_update(
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    cfg: PPOConfig,
) -> dict[str, float]:
    model.train()
    n = batch["action"].shape[0]
    adv_all = batch["adv"]
    adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
    metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0}
    extra = {}
    if "value" in batch and "outcome" in batch:
        ev = explained_variance(batch["value"], batch["outcome"])
        if np.isfinite(ev):  # NaN n'existe pas en JSON
            extra["explained_variance"] = ev
    updates = 0
    stop = False
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=batch["action"].device)
        for start in range(0, n, cfg.minibatch):
            idx = perm[start : start + cfg.minibatch]
            obs, mask = _inputs(batch, idx)
            logits, values = model(obs, mask)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(batch["action"][idx])
            ratio = torch.exp(logp - batch["logp"][idx])
            adv = adv_all[idx]
            policy_loss = -torch.min(
                ratio * adv, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv
            ).mean()
            value_loss = ((values - batch["ret"][idx]) ** 2).mean()
            entropy = dist.entropy().mean()
            if cfg.value_only:
                loss = value_loss
            else:
                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            if cfg.value_only:
                # Le tronc est partagé avec la politique : on ne modifie que la tête valeur.
                for name, p in model.named_parameters():
                    if not name.startswith("value_head."):
                        p.grad = None
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                log_ratio = logp - batch["logp"][idx]
                kl = ((ratio - 1) - log_ratio).mean().item()
                clipfrac = ((ratio - 1).abs() > cfg.clip).float().mean().item()
            metrics["policy_loss"] += policy_loss.item()
            metrics["value_loss"] += value_loss.item()
            metrics["entropy"] += entropy.item()
            metrics["kl"] += kl
            metrics["clipfrac"] += clipfrac
            updates += 1
            if kl > 1.5 * cfg.target_kl:
                stop = True
                break
        if stop:
            break
    return {**{k: v / max(updates, 1) for k, v in metrics.items()}, **extra}
