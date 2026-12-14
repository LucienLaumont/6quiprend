"""Transformer la vue d'un joueur en vecteur de nombres pour le réseau de neurones.

Espace d'actions unique de taille 108 :
    0..103   -> jouer la carte (index + 1)
    104..107 -> ramasser une rangée (dans l'ordre canonique, voir row_order)

Les rangées sont présentées au réseau triées par dernière carte croissante :
l'ordre dans lequel le moteur les stocke n'a pas de sens pour le jeu.
"""

from __future__ import annotations

import numpy as np

from engine import (
    BULLHEADS,
    HAND_SIZE,
    MAX_CARD,
    N_ROWS,
    ROW_LIMIT,
    DeckMode,
    PlayerView,
)
from engine.cards import MAX_PLAYERS, MIN_PLAYERS

N_ACTIONS = MAX_CARD + N_ROWS
ROW_ACTION = MAX_CARD  # première action « ramasser une rangée »

SCORE_SCALE = 66.0
PENALTY_SCALE = 10.0
ROW_FEATURES = MAX_CARD + ROW_LIMIT + 2  # dernière carte (one-hot), longueur (one-hot), pénalité, dernière carte / 104

_HAND = 0
_SEEN = _HAND + MAX_CARD
_UNSEEN = _SEEN + MAX_CARD
_PENDING = _UNSEEN + MAX_CARD
_ROWS = _PENDING + MAX_CARD
_PLAYERS = _ROWS + N_ROWS * ROW_FEATURES
_TURN = _PLAYERS + (MAX_PLAYERS - MIN_PLAYERS + 1)
_MISC = _TURN + HAND_SIZE
OBS_SIZE = _MISC + 5  # mode complet, décision de rangée, mon score, max et min des adversaires


def row_order(rows: tuple[tuple[int, ...], ...]) -> list[int]:
    """Indices des rangées du moteur, triés par dernière carte croissante."""
    return sorted(range(len(rows)), key=lambda i: rows[i][-1])


def _cards_index(cards) -> np.ndarray:
    return np.fromiter(cards, dtype=np.int64) - 1


def encode(view: PlayerView) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Renvoie (observation, masque des actions légales, ordre canonique des rangées)."""
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    obs[_HAND + _cards_index(view.hand)] = 1.0
    obs[_SEEN + _cards_index(view.seen)] = 1.0
    obs[_UNSEEN + _cards_index(view.unseen)] = 1.0

    order = row_order(view.rows)
    for k, i in enumerate(order):
        row = view.rows[i]
        base = _ROWS + k * ROW_FEATURES
        last = row[-1]
        obs[base + last - 1] = 1.0
        obs[base + MAX_CARD + len(row) - 1] = 1.0
        obs[base + MAX_CARD + ROW_LIMIT] = sum(BULLHEADS[c] for c in row) / PENALTY_SCALE
        obs[base + MAX_CARD + ROW_LIMIT + 1] = last / MAX_CARD

    obs[_PLAYERS + view.n_players - MIN_PLAYERS] = 1.0
    obs[_TURN + min(view.turn, HAND_SIZE - 1)] = 1.0

    others = [s for p, s in enumerate(view.scores) if p != view.player]
    obs[_MISC] = 1.0 if view.mode == DeckMode.FULL else 0.0
    obs[_MISC + 2] = view.scores[view.player] / SCORE_SCALE
    obs[_MISC + 3] = max(others) / SCORE_SCALE
    obs[_MISC + 4] = min(others) / SCORE_SCALE

    mask = np.zeros(N_ACTIONS, dtype=bool)
    if view.pending_card is not None:
        obs[_PENDING + view.pending_card - 1] = 1.0
        obs[_MISC + 1] = 1.0
        mask[ROW_ACTION:] = True
    else:
        mask[_cards_index(view.hand)] = True
    return obs, mask, order


def decode(action: int, order: list[int]) -> tuple[str, int]:
    """("card", numéro de carte) ou ("row", indice de rangée dans le moteur)."""
    if action < ROW_ACTION:
        return "card", action + 1
    return "row", order[action - ROW_ACTION]
