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
import torch.nn.functional as F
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


def _shared_input(mlp: nn.Sequential, local: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """mlp(cat([local, shared répété pour chaque élément])) sans construire ce grand tenseur.

    La première couche est linéaire : W·[x ; s] + b = W_x·x + (W_s·s + b). La part commune
    (W_s·s + b) est calculée une fois par exemple au lieu d'une fois par carte ou par rangée.
    Mêmes poids, même résultat (à l'arrondi près) ; ~2× moins de calcul pour le réseau.
    local (b, k, n_local), shared (b, n_shared) -> (b, k, sortie).
    """
    first = mlp[0]
    n_local = local.shape[-1]
    x = F.linear(local, first.weight[:, :n_local]) + F.linear(shared, first.weight[:, n_local:], first.bias)[:, None]
    for layer in mlp[1:]:
        x = layer(x)
    return x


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

        # Seules les cartes en main servent (résumé de la main et scores des cartes jouables) :
        # on ne calcule que celles-là (≤ 10 au lieu de 104). Résultat identique, ~10× moins de calcul.
        in_hand_all = cards[..., 0]
        k = max(int(in_hand_all.sum(1).max().item()), 1)
        idx = in_hand_all.topk(k, dim=1).indices  # (b, k) : cartes en main d'abord, puis bourrage
        sel = cards.gather(1, idx[..., None].expand(-1, -1, CARD_FEATURES))
        in_hand = sel[..., :1]
        hc = _shared_input(self.card_embed, sel, g)
        hand = (hc * in_hand).sum(1) / in_hand.sum(1).clamp(min=1.0)
        ctx = torch.cat([hand, g], dim=-1)

        sel_logits = _shared_input(self.card_head, hc, ctx).squeeze(-1)
        card_logits = torch.full((b, MAX_CARD), -1e9, dtype=obs.dtype, device=obs.device)
        card_logits = card_logits.scatter(1, idx, sel_logits)
        hr = _shared_input(self.row_embed, rows, g)
        row_logits = _shared_input(self.row_head, hr, ctx)

        logits = torch.cat([card_logits, row_logits.squeeze(-1)], dim=-1)
        logits = logits.masked_fill(~mask, -1e9)
        return logits, self.value_head(ctx).squeeze(-1)


def save_model(model: PolicyValueNet, path: str | Path, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


def _upgrade_state_dict(state: dict, model: PolicyValueNet) -> dict:
    """Adapte un ancien modèle à l'encodage actuel.

    Les nouvelles caractéristiques globales sont ajoutées en fin de vecteur : on complète
    la première couche par des poids nuls, l'ancien modèle se comporte donc à l'identique.
    """
    key = "global_net.0.weight"
    old = state.get(key)
    new_shape = model.state_dict()[key].shape
    if old is not None and old.shape[1] < new_shape[1]:
        pad = torch.zeros(old.shape[0], new_shape[1] - old.shape[1], dtype=old.dtype, device=old.device)
        state = {**state, key: torch.cat([old, pad], dim=1)}
    return state


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[PolicyValueNet, dict]:
    """Modèle + informations d'entraînement (objectif, récompense...) utiles à la recherche."""
    data = torch.load(path, map_location=device, weights_only=False)
    model = PolicyValueNet(**data["config"]).to(device)
    model.load_state_dict(_upgrade_state_dict(data["state_dict"], model))
    model.eval()
    args = data.get("args") or {}
    meta = {
        "episode": args.get("episode", "round"),  # anciens modèles : manches isolées
        "reward": args.get("reward", "absolute"),
        "win_bonus": args.get("win_bonus", 0.0) if args.get("episode") == "game" else 0.0,
        "reward_scale": 0.1,
        "iteration": data.get("iteration"),
    }
    return model, meta


def load_model(path: str | Path, device: str | torch.device = "cpu") -> PolicyValueNet:
    return load_checkpoint(path, device)[0]
