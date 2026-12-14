"""Interface commune à tous les joueurs (heuristiques, IA entraînée, humain via l'interface)."""

from __future__ import annotations

from typing import Protocol

from engine import PlayerView


class Agent(Protocol):
    name: str

    def choose_card(self, view: PlayerView) -> int:
        """Carte à jouer parmi view.hand."""
        ...

    def choose_row(self, view: PlayerView) -> int:
        """Rangée (0-3) à ramasser quand view.pending_card est plus basse que toutes les rangées."""
        ...

    def new_game(self) -> None:
        """Appelé au début de chaque partie (pour remettre un éventuel état à zéro)."""
        ...
