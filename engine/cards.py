"""Cartes, pénalités et constitution du paquet selon le mode de jeu."""

from __future__ import annotations

from enum import Enum

MAX_CARD = 104
HAND_SIZE = 10
N_ROWS = 4
ROW_LIMIT = 5  # la 6e carte posée sur une rangée la fait ramasser
MIN_PLAYERS = 2
MAX_PLAYERS = 10


class DeckMode(str, Enum):
    """Mode de constitution du paquet.

    REDUCED : seules les cartes 1 à 10n+4 sont utilisées (toutes sont jouées).
    FULL    : les 104 cartes sont mélangées, celles non distribuées ne sont jamais jouées.
    """

    REDUCED = "reduced"
    FULL = "full"


def bullheads(card: int) -> int:
    """Nombre de têtes de bœuf (points de pénalité) d'une carte."""
    if not 1 <= card <= MAX_CARD:
        raise ValueError(f"Carte invalide : {card}")
    if card == 55:
        return 7
    if card % 11 == 0:
        return 5
    if card % 10 == 0:
        return 3
    if card % 5 == 0:
        return 2
    return 1


# Table précalculée (index = numéro de carte, l'index 0 est inutilisé).
BULLHEADS = [0] + [bullheads(c) for c in range(1, MAX_CARD + 1)]


def deck_cards(mode: DeckMode, n_players: int) -> list[int]:
    """Cartes qui composent le paquet pour un mode et un nombre de joueurs."""
    if not MIN_PLAYERS <= n_players <= MAX_PLAYERS:
        raise ValueError(f"Nombre de joueurs invalide : {n_players}")
    if mode == DeckMode.REDUCED:
        return list(range(1, HAND_SIZE * n_players + N_ROWS + 1))
    return list(range(1, MAX_CARD + 1))
