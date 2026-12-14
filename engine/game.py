"""Moteur de jeu : état d'une partie, résolution des tours et des manches.

Le moteur est une machine à états, utilisable aussi bien par l'entraînement
(environnement RL) que par l'interface web :

    CHOOSE_CARDS  -> chaque joueur choisit une carte (submit_cards)
    CHOOSE_ROW    -> un joueur dont la carte est trop basse choisit la rangée à ramasser (choose_row)
    ROUND_OVER    -> la manche est finie, next_round() en démarre une nouvelle
    GAME_OVER     -> un joueur a atteint le score cible
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Mapping, Union

from .cards import BULLHEADS, HAND_SIZE, N_ROWS, ROW_LIMIT, DeckMode, deck_cards


@dataclass(frozen=True)
class GameConfig:
    n_players: int = 4
    mode: DeckMode = DeckMode.REDUCED
    target_score: int = 66  # la partie s'arrête à la fin de la manche où un joueur atteint ce score
    max_rounds: int | None = None  # limite optionnelle (ex. 1 pour entraîner sur une seule manche)

    def __post_init__(self) -> None:
        deck_cards(self.mode, self.n_players)  # valide le nombre de joueurs
        if self.max_rounds is not None and self.max_rounds < 1:
            raise ValueError("max_rounds doit être >= 1")


class Phase(str, Enum):
    CHOOSE_CARDS = "choose_cards"
    CHOOSE_ROW = "choose_row"
    ROUND_OVER = "round_over"
    GAME_OVER = "game_over"


# --- Événements (pour l'affichage et le débogage) --------------------------------


@dataclass(frozen=True)
class CardsRevealed:
    turn: int
    cards: dict[int, int]  # joueur -> carte


@dataclass(frozen=True)
class CardPlaced:
    player: int
    card: int
    row: int


@dataclass(frozen=True)
class RowTaken:
    player: int
    card: int  # carte qui démarre la nouvelle rangée
    row: int
    taken: tuple[int, ...]
    penalty: int
    reason: str  # "sixth" (6e carte) ou "lowest" (carte trop basse)


@dataclass(frozen=True)
class RoundEnded:
    round_index: int
    penalties: tuple[int, ...]
    scores: tuple[int, ...]


Event = Union[CardsRevealed, CardPlaced, RowTaken, RoundEnded]


# --- Vue d'un joueur (uniquement l'information à laquelle il a accès) -------------


@dataclass(frozen=True)
class PlayerView:
    player: int
    n_players: int
    mode: DeckMode
    deck: frozenset[int]  # cartes qui existent dans cette partie
    hand: tuple[int, ...]
    rows: tuple[tuple[int, ...], ...]
    seen: frozenset[int]  # cartes révélées pendant la manche (plateau initial compris)
    scores: tuple[int, ...]
    round_penalties: tuple[int, ...]
    turn: int
    round_index: int
    phase: Phase
    pending_card: int | None  # carte trop basse de ce joueur s'il doit choisir une rangée

    @property
    def unseen(self) -> frozenset[int]:
        """Cartes inconnues : mains adverses (+ cartes non distribuées en mode complet)."""
        return self.deck - self.seen - set(self.hand)


@dataclass
class _PendingChoice:
    player: int
    card: int


class Game:
    def __init__(self, config: GameConfig | None = None, seed: int | None = None) -> None:
        self.config = config or GameConfig()
        self.rng = random.Random(seed)
        self.n_players = self.config.n_players
        self.deck: frozenset[int] = frozenset(deck_cards(self.config.mode, self.n_players))
        self.scores = [0] * self.n_players
        self.round_index = -1
        self.events: list[Event] = []
        self.hands: list[list[int]] = []
        self.rows: list[list[int]] = []
        self.seen: set[int] = set()
        self.round_penalties: list[int] = []
        self.turn = 0
        self.phase = Phase.CHOOSE_CARDS
        self._queue: list[tuple[int, int]] = []  # (carte, joueur), triée par carte croissante
        self._pending: _PendingChoice | None = None
        self._start_round()

    # --- Manches ----------------------------------------------------------------

    def _start_round(self) -> None:
        cards = sorted(self.deck)
        self.rng.shuffle(cards)
        n = self.n_players
        self.hands = [sorted(cards[i * HAND_SIZE : (i + 1) * HAND_SIZE]) for i in range(n)]
        start = n * HAND_SIZE
        self.rows = [[c] for c in cards[start : start + N_ROWS]]
        self.seen = {r[0] for r in self.rows}
        self.round_penalties = [0] * n
        self.turn = 0
        self.round_index += 1
        self._queue = []
        self._pending = None
        self.phase = Phase.CHOOSE_CARDS

    def next_round(self) -> None:
        if self.phase != Phase.ROUND_OVER:
            raise RuntimeError(f"Impossible de démarrer une manche en phase {self.phase.value}")
        self._start_round()

    def _end_round(self) -> None:
        for p in range(self.n_players):
            self.scores[p] += self.round_penalties[p]
        self.events.append(
            RoundEnded(self.round_index, tuple(self.round_penalties), tuple(self.scores))
        )
        rounds_done = self.round_index + 1
        reached_limit = self.config.max_rounds is not None and rounds_done >= self.config.max_rounds
        if max(self.scores) >= self.config.target_score or reached_limit:
            self.phase = Phase.GAME_OVER
        else:
            self.phase = Phase.ROUND_OVER

    # --- Tours ------------------------------------------------------------------

    def legal_cards(self, player: int) -> list[int]:
        return list(self.hands[player])

    def target_row(self, card: int) -> int | None:
        """Rangée où la carte se pose (dernière carte la plus proche en dessous), ou None."""
        best_row, best_last = None, 0
        for i, row in enumerate(self.rows):
            last = row[-1]
            if best_last < last < card:
                best_row, best_last = i, last
        return best_row

    def submit_cards(self, choices: Mapping[int, int]) -> None:
        """Révèle simultanément une carte par joueur puis résout le tour."""
        if self.phase != Phase.CHOOSE_CARDS:
            raise RuntimeError(f"Impossible de jouer des cartes en phase {self.phase.value}")
        if set(choices) != set(range(self.n_players)):
            raise ValueError("Chaque joueur doit choisir exactement une carte")
        for p, c in choices.items():
            if c not in self.hands[p]:
                raise ValueError(f"Le joueur {p} n'a pas la carte {c}")
        for p, c in choices.items():
            self.hands[p].remove(c)
            self.seen.add(c)
        self.events.append(CardsRevealed(self.turn, dict(choices)))
        self._queue = sorted((c, p) for p, c in choices.items())
        self._resolve()

    def choose_row(self, player: int, row: int) -> None:
        """Le joueur dont la carte est trop basse ramasse la rangée choisie."""
        if self.phase != Phase.CHOOSE_ROW or self._pending is None:
            raise RuntimeError("Aucun choix de rangée en attente")
        if player != self._pending.player:
            raise ValueError(f"C'est au joueur {self._pending.player} de choisir une rangée")
        if not 0 <= row < N_ROWS:
            raise ValueError(f"Rangée invalide : {row}")
        card = self._pending.card
        self._take_row(player, card, row, reason="lowest")
        self._queue.pop(0)
        self._pending = None
        self._resolve()

    @property
    def pending_choice(self) -> tuple[int, int] | None:
        """(joueur, carte) si un choix de rangée est attendu."""
        return (self._pending.player, self._pending.card) if self._pending else None

    def _take_row(self, player: int, card: int, row: int, reason: str) -> None:
        taken = tuple(self.rows[row])
        penalty = sum(BULLHEADS[c] for c in taken)
        self.round_penalties[player] += penalty
        self.rows[row] = [card]
        self.events.append(RowTaken(player, card, row, taken, penalty, reason))

    def _resolve(self) -> None:
        while self._queue:
            card, player = self._queue[0]
            row = self.target_row(card)
            if row is None:
                self._pending = _PendingChoice(player, card)
                self.phase = Phase.CHOOSE_ROW
                return
            if len(self.rows[row]) >= ROW_LIMIT:
                self._take_row(player, card, row, reason="sixth")
            else:
                self.rows[row].append(card)
                self.events.append(CardPlaced(player, card, row))
            self._queue.pop(0)
        self.turn += 1
        if self.turn >= HAND_SIZE:
            self._end_round()
        else:
            self.phase = Phase.CHOOSE_CARDS

    def play_turn(
        self,
        choices: Mapping[int, int],
        row_chooser: Callable[["Game", int, int], int],
    ) -> None:
        """Joue un tour complet ; row_chooser(game, joueur, carte) -> rangée à ramasser."""
        self.submit_cards(choices)
        while self.phase == Phase.CHOOSE_ROW:
            player, card = self.pending_choice  # type: ignore[misc]
            self.choose_row(player, row_chooser(self, player, card))

    # --- Informations -----------------------------------------------------------

    def view(self, player: int) -> PlayerView:
        pending = self._pending.card if self._pending and self._pending.player == player else None
        return PlayerView(
            player=player,
            n_players=self.n_players,
            mode=self.config.mode,
            deck=self.deck,
            hand=tuple(self.hands[player]),
            rows=tuple(tuple(r) for r in self.rows),
            seen=frozenset(self.seen),
            scores=tuple(self.scores),
            round_penalties=tuple(self.round_penalties),
            turn=self.turn,
            round_index=self.round_index,
            phase=self.phase,
            pending_card=pending,
        )

    def row_penalty(self, row: int) -> int:
        return sum(BULLHEADS[c] for c in self.rows[row])

    def winners(self) -> list[int]:
        best = min(self.scores)
        return [p for p, s in enumerate(self.scores) if s == best]

    def clone(self) -> "Game":
        """Copie indépendante (utile pour les simulations)."""
        return copy.deepcopy(self)
