"""Réseau politique + valeur partagé (acteur-critique).

Architecture « par carte » :
    1. le contexte global passe dans un petit MLP -> g ;
    2. chaque carte (104) est décrite par ses caractéristiques + g, et transformée
       par le MÊME MLP (poids partagés) -> plongement h_c ;
    3. on résume la main par la moyenne des h_c des cartes en main ;
    4. un second MLP partagé donne un score (logit) par carte à partir de h_c,
       du résumé de la main et de g ; idem pour les 4 rangées ;
    5. la valeur (pénalités futures attendues) se calcule à partir de g et du résumé de main.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from engine import MAX_CARD, N_ROWS

from .encoding import CARD_FEATURES, CARDS_OFFSET, GLOBAL_FEATURES, ROW_FEATURES, ROWS_OFFSET


def _mlp(sizes: list[int], last_activation: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_activation:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class PolicyValueNet(nn.Module):
    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.config = {"hidden": hidden}
        h = hidden
        self.global_net = _mlp([GLOBAL_FEATURES, h, h])
        self.card_embed = _mlp([CARD_FEATURES + h, h, h])
        self.card_head = _mlp([3 * h, h, 1], last_activation=False)
        self.row_embed = _mlp([ROW_FEATURES + h, h, h])
        self.row_head = _mlp([3 * h, h, 1], last_activation=False)
        self.value_head = _mlp([2 * h, h, 1], last_activation=False)
        for head in (self.card_head, self.row_head):
            nn.init.orthogonal_(head[-1].weight, gain=0.01)  # politique presque uniforme au départ
            nn.init.zeros_(head[-1].bias)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = obs.shape[0]
        glob = obs[:, :GLOBAL_FEATURES]
        cards = obs[:, CARDS_OFFSET:ROWS_OFFSET].view(b, MAX_CARD, CARD_FEATURES)
        rows = obs[:, ROWS_OFFSET:].view(b, N_ROWS, ROW_FEATURES)

        g = self.global_net(glob)
        hc = self.card_embed(torch.cat([cards, g[:, None].expand(-1, MAX_CARD, -1)], dim=-1))
        in_hand = cards[..., :1]
        hand = (hc * in_hand).sum(1) / in_hand.sum(1).clamp(min=1.0)
        ctx = torch.cat([hand, g], dim=-1)

        card_logits = self.card_head(torch.cat([hc, ctx[:, None].expand(-1, MAX_CARD, -1)], dim=-1))
        hr = self.row_embed(torch.cat([rows, g[:, None].expand(-1, N_ROWS, -1)], dim=-1))
        row_logits = self.row_head(torch.cat([hr, ctx[:, None].expand(-1, N_ROWS, -1)], dim=-1))

        logits = torch.cat([card_logits.squeeze(-1), row_logits.squeeze(-1)], dim=-1)
        logits = logits.masked_fill(~mask, -1e9)
        return logits, self.value_head(ctx).squeeze(-1)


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
