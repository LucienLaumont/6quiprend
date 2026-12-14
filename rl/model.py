"""Réseau politique + valeur partagé (acteur-critique)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .encoding import N_ACTIONS, OBS_SIZE


class PolicyValueNet(nn.Module):
    """Un tronc commun, puis :
    - une tête politique : un score (logit) par action, les actions illégales sont masquées ;
    - une tête valeur : estimation des pénalités futures (en négatif, mises à l'échelle).
    """

    def __init__(self, hidden: int = 512, layers: int = 3) -> None:
        super().__init__()
        self.config = {"hidden": hidden, "layers": layers}
        mods: list[nn.Module] = []
        size = OBS_SIZE
        for _ in range(layers):
            mods += [nn.Linear(size, hidden), nn.ReLU()]
            size = hidden
        self.trunk = nn.Sequential(*mods)
        self.policy = nn.Linear(hidden, N_ACTIONS)
        self.value = nn.Linear(hidden, 1)
        # Petits poids en sortie : politique presque uniforme au départ.
        nn.init.orthogonal_(self.policy.weight, gain=0.01)
        nn.init.zeros_(self.policy.bias)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        logits = self.policy(h).masked_fill(~mask, -1e9)
        return logits, self.value(h).squeeze(-1)


def save_model(model: PolicyValueNet, path: str | Path, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


def load_model(path: str | Path, device: str | torch.device = "cpu") -> PolicyValueNet:
    data = torch.load(path, map_location=device, weights_only=False)
    model = PolicyValueNet(**data["config"]).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model
