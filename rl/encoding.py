"""Transformer la vue d'un joueur en nombres pour le réseau de neurones.

L'observation est un seul vecteur, découpé par le modèle en trois blocs :
    - global   : nombre de joueurs, tour, mode, scores, carte en attente...
    - cartes   : 104 × CARD_FEATURES, une ligne par numéro de carte
    - rangées  : 4 × ROW_FEATURES, rangées triées par dernière carte croissante

Les caractéristiques par carte décrivent les conséquences directes des règles
(rangée d'arrivée, écart, cartes inconnues qui peuvent s'intercaler...), pas une
stratégie : c'est au réseau d'apprendre quoi en faire.

Espace d'actions unique de taille 108 :
    0..103   -> jouer la carte (index + 1)
    104..107 -> ramasser une rangée (dans l'ordre canonique, voir row_order)
"""

from __future__ import annotations

import numpy as np

from engine import BULLHEADS, HAND_SIZE, MAX_CARD, N_ROWS, ROW_LIMIT, DeckMode, PlayerView
from engine.cards import MAX_PLAYERS, MIN_PLAYERS

N_ACTIONS = MAX_CARD + N_ROWS
ROW_ACTION = MAX_CARD  # première action « ramasser une rangée »

SCORE_SCALE = 66.0
PENALTY_SCALE = 10.0

LEGACY_GLOBAL_FEATURES = (MAX_PLAYERS - MIN_PLAYERS + 1) + HAND_SIZE + 9  # modèles v1/v2
GAME_FEATURES = 5  # situation de la partie (ajoutées en fin de bloc global)
GLOBAL_FEATURES = LEGACY_GLOBAL_FEATURES + GAME_FEATURES
CARD_FEATURES = 19
ROW_FEATURES = ROW_LIMIT + 4
CARDS_OFFSET = GLOBAL_FEATURES
ROWS_OFFSET = CARDS_OFFSET + MAX_CARD * CARD_FEATURES
OBS_SIZE = ROWS_OFFSET + N_ROWS * ROW_FEATURES

_CARDS = np.arange(1, MAX_CARD + 1)
_BULLHEADS = np.array([0] + [BULLHEADS[c] for c in range(1, MAX_CARD + 1)], dtype=np.float32)
_EYE5 = np.eye(ROW_LIMIT, dtype=np.float32)


def row_order(rows: tuple[tuple[int, ...], ...]) -> list[int]:
    """Indices des rangées du moteur, triés par dernière carte croissante."""
    return sorted(range(len(rows)), key=lambda i: rows[i][-1])


def _mask(cards) -> np.ndarray:
    """Vecteur indexé par numéro de carte (taille 105, l'index 0 est inutilisé)."""
    m = np.zeros(MAX_CARD + 1, dtype=np.float32)
    m[np.fromiter(cards, dtype=np.int64)] = 1.0
    return m


def encode(view: PlayerView) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Renvoie (observation, masque des actions légales, ordre canonique des rangées)."""
    order = row_order(view.rows)
    rows = [view.rows[i] for i in order]
    ends = np.array([r[-1] for r in rows])
    lengths = np.array([len(r) for r in rows])
    penalties = np.array([sum(BULLHEADS[c] for c in r) for r in rows], dtype=np.float32)

    hand = _mask(view.hand)
    seen = _mask(view.seen)
    unseen = _mask(view.unseen)
    n_unseen = max(unseen.sum(), 1.0)
    cum_unseen = np.cumsum(unseen)  # cum_unseen[k] = cartes inconnues <= k
    opponents = view.n_players - 1

    # Rangée d'arrivée de chaque carte (k = -1 : plus basse que toutes les rangées).
    k = np.searchsorted(ends, _CARDS, side="left") - 1
    lowest = k < 0
    kk = np.where(lowest, 0, k)
    last = np.where(lowest, 0, ends[kk])
    between = np.where(lowest, 0.0, cum_unseen[_CARDS - 1] - cum_unseen[last])

    cards = np.zeros((MAX_CARD, CARD_FEATURES), dtype=np.float32)
    cards[:, 0] = hand[1:]
    cards[:, 1] = seen[1:]
    cards[:, 2] = unseen[1:]
    cards[:, 3] = _CARDS / MAX_CARD
    cards[:, 4] = _BULLHEADS[1:] / 7.0
    cards[:, 5] = lowest
    cards[:, 6:11] = np.where(lowest[:, None], 0.0, _EYE5[lengths[kk] - 1])
    cards[:, 11] = np.where(lowest, 0.0, penalties[kk]) / PENALTY_SCALE
    cards[:, 12] = (_CARDS - last) * ~lowest / MAX_CARD
    cards[:, 13] = between / n_unseen
    cards[:, 14] = between / 10.0
    cards[:, 15] = opponents * between / n_unseen  # nb attendu de cartes adverses qui s'intercalent
    cards[:, 16] = cum_unseen[_CARDS - 1] / n_unseen  # part des inconnues plus basses que la carte
    cards[:, 17] = (k + 1) / N_ROWS  # rangée d'arrivée (1 à 4), 0 si trop basse
    cards[:, 18] = lowest * penalties.min() / PENALTY_SCALE

    row_feats = np.zeros((N_ROWS, ROW_FEATURES), dtype=np.float32)
    next_ends = np.append(ends[1:], MAX_CARD + 1)
    for i in range(N_ROWS):
        row_feats[i, : ROW_LIMIT] = _EYE5[lengths[i] - 1]
        row_feats[i, ROW_LIMIT] = penalties[i] / PENALTY_SCALE
        row_feats[i, ROW_LIMIT + 1] = ends[i] / MAX_CARD
        # cartes inconnues qui atterriraient sur cette rangée
        row_feats[i, ROW_LIMIT + 2] = (cum_unseen[next_ends[i] - 1] - cum_unseen[ends[i]]) / n_unseen
        row_feats[i, ROW_LIMIT + 3] = float(penalties[i] == penalties.min())

    glob = np.zeros(GLOBAL_FEATURES, dtype=np.float32)
    o = 0
    glob[o + view.n_players - MIN_PLAYERS] = 1.0
    o += MAX_PLAYERS - MIN_PLAYERS + 1
    glob[o + min(view.turn, HAND_SIZE - 1)] = 1.0
    o += HAND_SIZE
    others = [s for p, s in enumerate(view.scores) if p != view.player]
    glob[o] = 1.0 if view.mode == DeckMode.FULL else 0.0
    glob[o + 1] = 1.0 if view.pending_card is not None else 0.0
    glob[o + 2] = view.scores[view.player] / SCORE_SCALE
    glob[o + 3] = max(others) / SCORE_SCALE
    glob[o + 4] = min(others) / SCORE_SCALE
    glob[o + 5] = unseen.sum() / MAX_CARD
    glob[o + 6] = len(view.hand) / HAND_SIZE
    if view.pending_card is not None:
        glob[o + 7] = view.pending_card / MAX_CARD
        glob[o + 8] = BULLHEADS[view.pending_card] / 7.0

    # Situation de la partie : c'est elle qui permet de jouer pour gagner, pas seulement pour limiter la casse.
    o = LEGACY_GLOBAL_FEATURES
    target = float(max(view.target_score, 1))
    mine = view.scores[view.player]
    opp_mean = sum(others) / len(others)
    glob[o] = opp_mean / target
    glob[o + 1] = max(target - max(view.scores), 0.0) / target  # distance à la fin de partie
    glob[o + 2] = (mine - opp_mean) / target  # négatif = je mène
    glob[o + 3] = sum(s < mine for s in others) / len(others)  # part des adversaires devant moi
    glob[o + 4] = min(view.round_index, 10) / 10.0

    obs =np.concatenate([glob, cards.ravel(), row_feats.ravel()])

    mask = np.zeros(N_ACTIONS, dtype=bool)
    if view.pending_card is not None:
        mask[ROW_ACTION:] = True
    else:
        mask[np.fromiter(view.hand, dtype=np.int64) - 1] = True
    return obs, mask, order


def decode(action: int, order: list[int]) -> tuple[str, int]:
    """("card", numéro de carte) ou ("row", indice de rangée dans le moteur)."""
    if action < ROW_ACTION:
        return "card", action + 1
    return "row", order[action - ROW_ACTION]
