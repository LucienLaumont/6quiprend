"""Joueurs de référence : aléatoire, plus petit écart, et comptage de cartes."""

from __future__ import annotations

import random
from math import comb

from engine import BULLHEADS, ROW_LIMIT, PlayerView


def row_penalty(row: tuple[int, ...]) -> int:
    return sum(BULLHEADS[c] for c in row)


def target_row(rows: tuple[tuple[int, ...], ...], card: int) -> int | None:
    """Rangée où la carte se poserait (dernière carte la plus proche en dessous), ou None."""
    best_row, best_last = None, 0
    for i, row in enumerate(rows):
        if best_last < row[-1] < card:
            best_row, best_last = i, row[-1]
    return best_row


def cheapest_row(view: PlayerView) -> int:
    """Rangée la moins pénalisante ; à égalité, celle qui a le moins de cartes."""
    return min(range(len(view.rows)), key=lambda i: (row_penalty(view.rows[i]), len(view.rows[i])))


class RandomAgent:
    """Joue une carte et ramasse une rangée au hasard."""

    def __init__(self, seed: int | None = None) -> None:
        self.name = "random"
        self.rng = random.Random(seed)

    def new_game(self) -> None:
        pass

    def choose_card(self, view: PlayerView) -> int:
        return self.rng.choice(view.hand)

    def choose_row(self, view: PlayerView) -> int:
        return self.rng.randrange(len(view.rows))


class SmallestGapAgent:
    """Pose la carte la plus proche d'une fin de rangée non pleine.

    Si aucune carte ne peut se poser sans risque, joue la carte qui coûte le moins
    (ramasser la rangée pleine, ou la rangée la moins chère pour une carte trop basse).
    """

    def __init__(self) -> None:
        self.name = "smallest_gap"

    def new_game(self) -> None:
        pass

    def choose_card(self, view: PlayerView) -> int:
        safe, costly = [], []
        for card in view.hand:
            row = target_row(view.rows, card)
            if row is None:
                costly.append((min(row_penalty(r) for r in view.rows), card))
            elif len(view.rows[row]) >= ROW_LIMIT:
                costly.append((row_penalty(view.rows[row]), card))
            else:
                safe.append((card - view.rows[row][-1], card))
        if safe:
            return min(safe)[1]
        return min(costly)[1]

    def choose_row(self, view: PlayerView) -> int:
        return cheapest_row(view)


def _binom_pmf(k: int, n: int, p: float) -> float:
    return comb(n, k) * p**k * (1 - p) ** (n - k)


class CountingAgent:
    """Estime le coût espéré de chaque carte grâce au comptage des cartes.

    Pour une carte qui se pose sur une rangée, chaque adversaire joue une carte tirée
    parmi les cartes inconnues : la probabilité qu'elle s'intercale avant la nôtre sur
    la même rangée vaut (cartes inconnues dans l'intervalle) / (cartes inconnues).
    On en déduit la loi du nombre de cartes qui arrivent avant la nôtre, donc la
    probabilité d'être la 6e carte et la pénalité espérée.
    """

    def __init__(self) -> None:
        self.name = "counting"

    def new_game(self) -> None:
        pass

    def card_costs(self, view: PlayerView) -> dict[int, float]:
        unseen = view.unseen
        n_unseen = max(len(unseen), 1)
        opponents = view.n_players - 1
        cheapest = min(row_penalty(r) for r in view.rows)
        costs: dict[int, float] = {}
        for card in view.hand:
            row_idx = target_row(view.rows, card)
            if row_idx is None:
                costs[card] = float(cheapest)
                continue
            row = view.rows[row_idx]
            between = [c for c in unseen if row[-1] < c < card]
            p = len(between) / n_unseen
            avg_bh = sum(BULLHEADS[c] for c in between) / len(between) if between else 1.0
            cost = 0.0
            for x in range(opponents + 1):
                prob = _binom_pmf(x, opponents, p)
                if prob == 0.0:
                    continue
                length, penalty = len(row), float(row_penalty(row))
                for _ in range(x):  # cartes adverses posées avant la nôtre sur cette rangée
                    if length >= ROW_LIMIT:
                        length, penalty = 1, avg_bh
                    else:
                        length, penalty = length + 1, penalty + avg_bh
                if length >= ROW_LIMIT:
                    cost += prob * penalty
            costs[card] = cost
        return costs

    def choose_card(self, view: PlayerView) -> int:
        costs = self.card_costs(view)

        def gap(card: int) -> int:
            row = target_row(view.rows, card)
            return card - view.rows[row][-1] if row is not None else 1000

        # À coût proche, on préfère la carte la plus proche d'une fin de rangée.
        return min(costs, key=lambda c: (round(costs[c], 2), gap(c)))

    def choose_row(self, view: PlayerView) -> int:
        return cheapest_row(view)
