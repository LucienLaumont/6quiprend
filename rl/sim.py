"""Simulateur par lots : de nombreuses parties à la fois, dans des tenseurs (CPU ou GPU).

Mêmes règles que `engine.Game`, mais B parties avancent ensemble et l'encodage pour le réseau
se calcule d'un bloc, sans boucle Python par partie. Sert aux simulations massives
(conseiller, génération de données) ; `engine.Game` reste la référence lisible des règles.

Toutes les parties d'un lot ont le même nombre de joueurs P (le mode peut varier).
Représentation :
    hand   (B, P, 105) bool   cartes en main (index = numéro de carte, 0 inutilisé)
    seen   (B, 105)    bool   cartes révélées pendant la manche (plateau initial compris)
    deck   (B, 105)    bool   cartes qui existent dans la partie
    rows   (B, 4, 5)   long   rangées, TOUJOURS triées par dernière carte croissante (0 = vide)
    rlen   (B, 4)      long   longueur des rangées
    slot   (B, 4)      long   place de chaque rangée dans le moteur de référence (`Game.rows`) :
                              départage les rangées équivalentes comme les joueurs à règles
    scores (B, P)      long   scores des manches terminées
    rpen   (B, P)      long   têtes ramassées pendant la manche en cours
Les rangées étant triées, l'indice de rangée est directement celui des actions « ramasser »
du réseau (même ordre que `encoding.row_order`).
"""

from __future__ import annotations

import random
from typing import Callable

import torch

from engine import BULLHEADS, HAND_SIZE, MAX_CARD, N_ROWS, ROW_LIMIT, DeckMode, Phase, PlayerView, deck_cards
from engine.cards import MAX_PLAYERS, MIN_PLAYERS

from .encoding import (
    CARD_FEATURES,
    GLOBAL_FEATURES,
    LEGACY_GLOBAL_FEATURES,
    N_ACTIONS,
    PENALTY_SCALE,
    ROW_ACTION,
    ROW_FEATURES,
    SCORE_SCALE,
)

C = MAX_CARD + 1
RowChooser = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
"""(parties, joueurs, cartes trop basses) -> indice de la rangée ramassée (ordre trié)."""

_CONST: dict[str, dict[str, torch.Tensor]] = {}


def _const(device: torch.device) -> dict[str, torch.Tensor]:
    key = str(device)
    if key not in _CONST:
        _CONST[key] = {
            "bh": torch.tensor(BULLHEADS, dtype=torch.long, device=device),
            "bhf": torch.tensor(BULLHEADS, dtype=torch.float32, device=device),
            "cards": torch.arange(1, C, device=device),
            "eye5": torch.eye(ROW_LIMIT, device=device),
        }
    return _CONST[key]


def engine_shuffle_keys(rng: random.Random, mode: DeckMode | str, n_players: int) -> torch.Tensor:
    """Clés de mélange (105,) qui reproduisent la prochaine manche de `engine.Game` tirée par `rng`.

    `Game` mélange le paquet trié avec son générateur à chaque manche : avec le générateur d'une
    partie créée par `Game(config, seed)`, les appels successifs donnent ses manches successives.
    """
    cards = sorted(deck_cards(DeckMode(mode), n_players))
    rng.shuffle(cards)
    keys = torch.full((C,), 2.0)
    keys[cards] = torch.arange(len(cards), dtype=torch.float32) / (len(cards) + 1)
    return keys


class Sim:
    def __init__(self, n_games: int, n_players: int, mode: DeckMode | str = DeckMode.REDUCED,
                 target_score: int = 66, device: str | torch.device = "cpu",
                 generator: torch.Generator | None = None, deal: bool = True) -> None:
        self.B, self.P = n_games, n_players
        self.target_score = target_score
        self.device = torch.device(device)
        self.gen = generator
        self.k = _const(self.device)
        B, P, dev = n_games, n_players, self.device
        mode = DeckMode(mode)
        deck = torch.zeros(C, dtype=torch.bool, device=dev)
        deck[deck_cards(mode, n_players)] = True
        self.deck = deck.expand(B, C).clone()
        self.full = torch.full((B,), mode == DeckMode.FULL, device=dev)
        self.hand = torch.zeros(B, P, C, dtype=torch.bool, device=dev)
        self.seen = torch.zeros(B, C, dtype=torch.bool, device=dev)
        self.rows = torch.zeros(B, N_ROWS, ROW_LIMIT, dtype=torch.long, device=dev)
        self.rlen = torch.ones(B, N_ROWS, dtype=torch.long, device=dev)
        self.slot = torch.arange(N_ROWS, device=dev).expand(B, N_ROWS).clone()
        self.scores = torch.zeros(B, P, dtype=torch.long, device=dev)
        self.rpen = torch.zeros(B, P, dtype=torch.long, device=dev)
        self.turn = torch.zeros(B, dtype=torch.long, device=dev)
        self.round_index = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.round_over = torch.zeros(B, dtype=torch.bool, device=dev)
        self.game_over = torch.zeros(B, dtype=torch.bool, device=dev)
        if deal:
            self.deal(torch.arange(B, device=dev))

    # --- Construction ---------------------------------------------------------------------

    @classmethod
    def from_view(cls, view: PlayerView, hands: torch.Tensor, device: str | torch.device = "cpu",
                  generator: torch.Generator | None = None) -> "Sim":
        """Une partie par main tirée : hands (S, P, h) numéros de cartes, la ligne du joueur
        `view.player` étant sa vraie main. Le reste de l'état est celui de la vue."""
        if view.phase != Phase.CHOOSE_CARDS:
            raise ValueError("Simulation possible seulement en phase de choix des cartes")
        S = hands.shape[0]
        sim = cls(S, view.n_players, view.mode, view.target_score, device, generator, deal=False)
        dev = sim.device
        hands = hands.to(dev)
        sim.hand.scatter_(2, hands, True)
        seen = torch.zeros(C, dtype=torch.bool, device=dev)
        seen[list(view.seen)] = True
        sim.seen[:] = seen
        order = sorted(range(len(view.rows)), key=lambda i: view.rows[i][-1])
        for j, i in enumerate(order):
            r = view.rows[i]
            sim.rows[:, j, : len(r)] = torch.tensor(r, device=dev)
            sim.rlen[:, j] = len(r)
            sim.slot[:, j] = i
        sim.scores[:] = torch.tensor(view.scores, device=dev)
        sim.rpen[:] = torch.tensor(view.round_penalties, device=dev)
        sim.turn[:] = view.turn
        sim.round_index[:] = view.round_index
        return sim

    _STATE = ("deck", "full", "hand", "seen", "rows", "rlen", "slot", "scores", "rpen", "turn",
              "round_index", "round_over", "game_over")

    @classmethod
    def cat(cls, sims: list["Sim"]) -> "Sim":
        """Réunit plusieurs lots (même nombre de joueurs et même score cible) en un seul."""
        if len(sims) == 1:
            return sims[0]
        first = sims[0]
        if any(s.P != first.P or s.target_score != first.target_score for s in sims):
            raise ValueError("Lots incompatibles")
        out = Sim.__new__(Sim)
        out.__dict__.update(first.__dict__)
        out.B = sum(s.B for s in sims)
        for name in cls._STATE:
            setattr(out, name, torch.cat([getattr(s, name) for s in sims]))
        return out

    def repeat_interleave(self, k: int) -> "Sim":
        """Chaque partie recopiée k fois de suite (parties b*k .. b*k+k-1)."""
        out = Sim.__new__(Sim)
        out.__dict__.update(self.__dict__)
        out.B = self.B * k
        for name in self._STATE:
            setattr(out, name, getattr(self, name).repeat_interleave(k, dim=0))
        return out

    def deal(self, games: torch.Tensor, keys: torch.Tensor | None = None) -> None:
        """Nouvelle manche pour les parties `games` ; keys (len(games), 105) : clés de mélange
        (des clés identiques donnent des distributions identiques)."""
        m = games.numel()
        if m == 0:
            return
        P = self.P
        if keys is None:
            keys = torch.rand(m, C, device=self.device, generator=self.gen)
        keys = keys.masked_fill(~self.deck[games], 2.0)
        perm = keys.argsort(dim=1)
        hand = torch.zeros(m, P, C, dtype=torch.bool, device=self.device)
        hand.scatter_(2, perm[:, : P * HAND_SIZE].view(m, P, HAND_SIZE), True)
        self.hand[games] = hand
        # Rangées de départ dans l'ordre du mélange (= places du moteur), puis triées.
        starts, slot = perm[:, P * HAND_SIZE : P * HAND_SIZE + N_ROWS].sort(dim=1)
        rows = torch.zeros(m, N_ROWS, ROW_LIMIT, dtype=torch.long, device=self.device)
        rows[:, :, 0] = starts
        self.rows[games] = rows
        self.rlen[games] = 1
        self.slot[games] = slot
        seen = torch.zeros(m, C, dtype=torch.bool, device=self.device)
        seen.scatter_(1, starts, True)
        self.seen[games] = seen
        self.rpen[games] = 0
        self.turn[games] = 0
        self.round_index[games] += 1
        self.round_over[games] = False

    # --- Règles ----------------------------------------------------------------------------

    def ends(self, games: torch.Tensor | slice = slice(None)) -> torch.Tensor:
        return self.rows[games].gather(2, (self.rlen[games] - 1)[..., None]).squeeze(2)

    def row_penalties(self, games: torch.Tensor | slice = slice(None)) -> torch.Tensor:
        return self.k["bh"][self.rows[games]].sum(2)

    def total_penalties(self) -> torch.Tensor:
        return self.scores + self.rpen

    def play(self, cards: torch.Tensor, games: torch.Tensor, row_chooser: RowChooser) -> None:
        """Joue un tour dans les parties `games` : cards (len(games), P) une carte par joueur.

        Les cartes sont révélées ensemble puis posées de la plus petite à la plus grande ;
        row_chooser est appelé pour les cartes plus basses que toutes les rangées.
        """
        m = games.numel()
        if m == 0:
            return
        P = self.P
        players = torch.arange(P, device=self.device)
        g2 = games[:, None].expand(m, P)
        if not bool(self.hand[g2, players[None, :], cards].all()):
            raise ValueError("Carte jouée absente de la main")
        self.hand[g2, players[None, :], cards] = False
        self.seen[g2, cards] = True
        order_cards, order_players = cards.sort(dim=1)
        for j in range(P):
            c, p = order_cards[:, j], order_players[:, j]
            t = (self.ends(games) < c[:, None]).sum(1) - 1
            low = t < 0
            if bool(low.any()):
                li = low.nonzero().squeeze(1)
                t = t.clone()
                t[li] = row_chooser(games[li], p[li], c[li]).to(t.dtype)
            take = low | (self.rlen[games, t] >= ROW_LIMIT)
            if bool(take.any()):
                gi, ti = games[take], t[take]
                self.rpen[gi, p[take]] += self.k["bh"][self.rows[gi, ti]].sum(1)
                self.rows[gi, ti] = 0
                self.rows[gi, ti, 0] = c[take]
                self.rlen[gi, ti] = 1
            put = ~take
            if bool(put.any()):
                ga, ta = games[put], t[put]
                self.rows[ga, ta, self.rlen[ga, ta]] = c[put]
                self.rlen[ga, ta] += 1
            if bool(low.any()):  # la nouvelle rangée a la plus petite fin : on retrie
                gl = games[low]
                order = self.ends(gl).argsort(dim=1)
                self.rows[gl] = self.rows[gl].gather(1, order[..., None].expand(-1, -1, ROW_LIMIT))
                self.rlen[gl] = self.rlen[gl].gather(1, order)
                self.slot[gl] = self.slot[gl].gather(1, order)
        self.turn[games] += 1
        ended = games[self.turn[games] >= HAND_SIZE]
        if ended.numel():
            self.scores[ended] += self.rpen[ended]
            self.rpen[ended] = 0
            over = self.scores[ended].max(dim=1).values >= self.target_score
            self.game_over[ended] = over
            self.round_over[ended] = ~over

    def winners_share(self, player: torch.Tensor | int) -> torch.Tensor:
        """Part de victoire du joueur (égalités partagées), pour chaque partie."""
        best = self.scores.min(dim=1, keepdim=True).values
        is_best = self.scores == best
        p = torch.as_tensor(player, device=self.device).expand(self.B)
        mine = is_best.gather(1, p[:, None]).squeeze(1)
        return mine.float() / is_best.sum(1).float()

    # --- Encodage (identique à encoding.encode_batch) ----------------------------------------

    def encode(self, games: torch.Tensor, players: torch.Tensor,
               pending: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Observations (n, OBS_SIZE) et masques (n, N_ACTIONS) des joueurs `players` dans `games`.

        pending (n,) : carte trop basse en attente de choix de rangée (0 = aucune).
        """
        n = games.numel()
        k, dev, P = self.k, self.device, self.P
        ar = torch.arange(n, device=dev)
        hand = self.hand[games, players].float()
        seen = self.seen[games].float()
        deck = self.deck[games].float()
        ends = self.ends(games)
        lengths = self.rlen[games]
        penalties = self.row_penalties(games).float()
        scores = self.scores[games].float()
        if pending is None:
            pending = torch.zeros(n, dtype=torch.long, device=dev)
        has_pending = pending > 0

        glob = torch.zeros(n, GLOBAL_FEATURES, device=dev)
        o_turn = MAX_PLAYERS - MIN_PLAYERS + 1
        o_misc = o_turn + HAND_SIZE
        o_game = LEGACY_GLOBAL_FEATURES
        glob[:, P - MIN_PLAYERS] = 1.0
        glob[ar, o_turn + self.turn[games].clamp(max=HAND_SIZE - 1)] = 1.0
        mine = scores.gather(1, players[:, None]).squeeze(1)
        is_other = torch.ones(n, P, dtype=torch.bool, device=dev)
        is_other[ar, players] = False
        others_max = scores.masked_fill(~is_other, -1e9).max(1).values
        others_min = scores.masked_fill(~is_other, 1e9).min(1).values
        opp_mean = (scores * is_other).sum(1) / (P - 1)
        glob[:, o_misc] = self.full[games].float()
        glob[:, o_misc + 1] = has_pending.float()
        glob[:, o_misc + 2] = mine / SCORE_SCALE
        glob[:, o_misc + 3] = others_max / SCORE_SCALE
        glob[:, o_misc + 4] = others_min / SCORE_SCALE
        glob[:, o_misc + 6] = hand.sum(1) / HAND_SIZE
        glob[:, o_misc + 7] = has_pending * pending / MAX_CARD
        glob[:, o_misc + 8] = has_pending * k["bhf"][pending] / 7.0
        target = float(max(self.target_score, 1))
        glob[:, o_game] = opp_mean / target
        glob[:, o_game + 1] = (target - scores.max(1).values).clamp(min=0.0) / target
        glob[:, o_game + 2] = (mine - opp_mean) / target
        glob[:, o_game + 3] = ((scores < mine[:, None]) & is_other).sum(1) / (P - 1)
        glob[:, o_game + 4] = self.round_index[games].clamp(max=10) / 10.0

        unseen = deck * (1.0 - seen) * (1.0 - hand)
        unseen_count = unseen.sum(1)
        glob[:, o_misc + 5] = unseen_count / MAX_CARD
        n_unseen = unseen_count.clamp(min=1.0)[:, None]
        cum = unseen.cumsum(1)  # cum[:, c] = cartes inconnues <= c

        cards_n = k["cards"]
        kk = (ends[:, None, :] < cards_n[None, :, None]).sum(2) - 1  # (n, 104)
        lowest = kk < 0
        kc = kk.clamp(min=0)
        last = torch.where(lowest, 0, ends.gather(1, kc))
        cum_below = cum[:, :MAX_CARD]  # cartes inconnues < c (index c-1)
        between = torch.where(lowest, 0.0, cum_below - cum.gather(1, last))
        target_len = lengths.gather(1, kc)
        target_pen = penalties.gather(1, kc)
        lowf = lowest.float()

        cf = torch.zeros(n, MAX_CARD, CARD_FEATURES, device=dev)
        cf[:, :, 0] = hand[:, 1:]
        cf[:, :, 1] = seen[:, 1:]
        cf[:, :, 2] = unseen[:, 1:]
        cf[:, :, 3] = cards_n / MAX_CARD
        cf[:, :, 4] = k["bhf"][1:] / 7.0
        cf[:, :, 5] = lowf
        cf[:, :, 6:11] = k["eye5"][target_len - 1] * (1.0 - lowf)[..., None]
        cf[:, :, 11] = torch.where(lowest, 0.0, target_pen) / PENALTY_SCALE
        cf[:, :, 12] = (cards_n - last) * (1.0 - lowf) / MAX_CARD
        cf[:, :, 13] = between / n_unseen
        cf[:, :, 14] = between / 10.0
        cf[:, :, 15] = (P - 1) * between / n_unseen
        cf[:, :, 16] = cum_below / n_unseen
        cf[:, :, 17] = (kk + 1) / N_ROWS
        cf[:, :, 18] = lowf * penalties.min(1, keepdim=True).values / PENALTY_SCALE

        rf = torch.zeros(n, N_ROWS, ROW_FEATURES, device=dev)
        next_ends = torch.cat([ends[:, 1:], torch.full((n, 1), MAX_CARD + 1, device=dev)], dim=1)
        rf[:, :, :ROW_LIMIT] = k["eye5"][lengths - 1]
        rf[:, :, ROW_LIMIT] = penalties / PENALTY_SCALE
        rf[:, :, ROW_LIMIT + 1] = ends / MAX_CARD
        rf[:, :, ROW_LIMIT + 2] = (cum.gather(1, next_ends - 1) - cum.gather(1, ends)) / n_unseen
        rf[:, :, ROW_LIMIT + 3] = (penalties == penalties.min(1, keepdim=True).values).float()

        obs = torch.cat([glob, cf.view(n, -1), rf.view(n, -1)], dim=1)
        mask = torch.zeros(n, N_ACTIONS, dtype=torch.bool, device=dev)
        mask[:, :ROW_ACTION] = self.hand[games, players, 1:] & ~has_pending[:, None]
        mask[:, ROW_ACTION:] = has_pending[:, None]
        return obs, mask

    # --- Lien avec le moteur de référence -----------------------------------------------------

    def view(self, game: int, player: int, pending: int = 0) -> PlayerView:
        """Vue d'un joueur au format du moteur (tests, joueurs à règles)."""
        by_slot = sorted(range(N_ROWS), key=lambda j: int(self.slot[game, j]))  # ordre du moteur
        rows = tuple(tuple(int(c) for c in self.rows[game, j, : int(self.rlen[game, j])]) for j in by_slot)
        if bool(self.game_over[game]):
            phase = Phase.GAME_OVER
        elif bool(self.round_over[game]):
            phase = Phase.ROUND_OVER
        else:
            phase = Phase.CHOOSE_ROW if pending else Phase.CHOOSE_CARDS
        return PlayerView(
            player=player,
            n_players=self.P,
            mode=DeckMode.FULL if bool(self.full[game]) else DeckMode.REDUCED,
            deck=frozenset(self.deck[game].nonzero().squeeze(1).tolist()),
            hand=tuple(self.hand[game, player].nonzero().squeeze(1).tolist()),
            rows=rows,
            seen=frozenset(self.seen[game].nonzero().squeeze(1).tolist()),
            scores=tuple(self.scores[game].tolist()),
            round_penalties=tuple(self.rpen[game].tolist()),
            turn=int(self.turn[game]),
            round_index=int(self.round_index[game]),
            phase=phase,
            pending_card=pending or None,
            target_score=self.target_score,
        )
