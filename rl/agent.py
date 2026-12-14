"""Joueur piloté par un réseau entraîné (même interface que les joueurs heuristiques)."""

from __future__ import annotations

from pathlib import Path

import torch

from engine import PlayerView

from .encoding import decode, encode
from .model import PolicyValueNet, load_model


class RLAgent:
    def __init__(
        self,
        model: PolicyValueNet,
        greedy: bool = True,
        name: str = "rl",
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.greedy = greedy
        self.name = name
        self.device = device
        self.generator = torch.Generator(device=device)
        if seed is not None:
            self.generator.manual_seed(seed)

    @classmethod
    def from_checkpoint(cls, path: str | Path, **kwargs) -> "RLAgent":
        device = kwargs.get("device", "cpu")
        kwargs.setdefault("name", f"rl:{Path(path).stem}")
        return cls(load_model(path, device), **kwargs)

    def new_game(self) -> None:
        pass

    @torch.no_grad()
    def action_probs(self, view: PlayerView) -> dict[int, float]:
        """Probabilité donnée à chaque option (carte ou rangée du moteur)."""
        obs, mask, order = encode(view)
        logits, _ = self.model(
            torch.from_numpy(obs)[None].to(self.device), torch.from_numpy(mask)[None].to(self.device)
        )
        probs = torch.softmax(logits[0], dim=-1).cpu()
        return {decode(int(a), order)[1]: probs[a].item() for a in mask.nonzero()[0]}

    @torch.no_grad()
    def _act(self, view: PlayerView) -> int:
        obs, mask, order = encode(view)
        logits, _ = self.model(
            torch.from_numpy(obs)[None].to(self.device), torch.from_numpy(mask)[None].to(self.device)
        )
        if self.greedy:
            action = int(logits[0].argmax())
        else:
            probs = torch.softmax(logits[0], dim=-1)
            action = int(torch.multinomial(probs, 1, generator=self.generator))
        return decode(action, order)[1]

    def choose_card(self, view: PlayerView) -> int:
        return self._act(view)

    def choose_row(self, view: PlayerView) -> int:
        return self._act(view)
