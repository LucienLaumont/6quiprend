"""Joueurs pour le simulateur par lots : les mêmes décisions que les joueurs de référence, sur B parties à la fois.

Chaque joueur répond à deux questions, pour n demandes (parties `games`, joueurs `players`) :
    cards(sim, games, players)          -> numéros des cartes jouées (n,)
    rows(sim, games, players, pending)  -> rangée ramassée pour une carte trop basse,
                                           en indice TRIÉ du simulateur (n,)

`counting` et `smallest_gap` reproduisent `agents.heuristic` à l'identique, départage des égalités
compris (la place des rangées dans le moteur est suivie par `Sim.slot`). `random` tire au hasard
comme `RandomAgent`, avec un autre générateur : mêmes lois, pas les mêmes tirages.
"""

from __future__ import annotations

from math import comb

import torch

from engine import MAX_CARD, N_ROWS, ROW_LIMIT

from .encoding import ROW_ACTION
from .model import PolicyValueNet
from .sim import Sim

_GAP_LOW = 1000  # `CountingAgent` : écart d'une carte trop basse


def _targets(sim: Sim, games: torch.Tensor):
    """Pour chaque carte 1..104 : rangée d'arrivée (indice trié) et si elle est trop basse."""
    ends = sim.ends(games)  # (n, 4), croissantes
    cards = sim.k["cards"]
    kk = (ends[:, None, :] < cards[None, :, None]).sum(2) - 1  # (n, 104)
    low = kk < 0
    return kk.clamp(min=0), low, ends


def cheapest_rows(sim: Sim, games: torch.Tensor) -> torch.Tensor:
    """`agents.heuristic.cheapest_row` : moins de têtes, puis moins de cartes, puis première place du moteur."""
    key = sim.row_penalties(games) * 100 + sim.rlen[games] * 10 + sim.slot[games]
    return key.argmin(1)


class SimSmallestGap:
    name = "smallest_gap"

    def cards(self, sim: Sim, games: torch.Tensor, players: torch.Tensor) -> torch.Tensor:
        hand = sim.hand[games, players, 1:]
        kc, low, ends = _targets(sim, games)
        pens = sim.row_penalties(games)
        cards = sim.k["cards"][None, :]
        full = sim.rlen[games].gather(1, kc) >= ROW_LIMIT
        safe = ~low & ~full
        gap = cards - ends.gather(1, kc)
        cost = torch.where(low, pens.min(1, keepdim=True).values, pens.gather(1, kc))
        # Une carte sûre passe avant toute carte coûteuse ; sinon (écart | coût, puis carte) le plus petit.
        key = torch.where(safe, gap * 1000 + cards, 1_000_000 + cost * 1000 + cards).float()
        key = key.masked_fill(~hand, float("inf"))
        return key.argmin(1) + 1

    def rows(self, sim: Sim, games: torch.Tensor, players: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
        return cheapest_rows(sim, games)


class SimCounting:
    """`agents.heuristic.CountingAgent` : coût espéré de chaque carte par comptage des cartes inconnues."""

    name = "counting"

    def card_costs(self, sim: Sim, games: torch.Tensor, players: torch.Tensor) -> torch.Tensor:
        """Coût espéré (n, 104) en float64, comme les flottants Python de la référence."""
        f64 = torch.float64
        hand = sim.hand[games, players]
        unseen = (sim.deck[games] & ~sim.seen[games] & ~hand).to(f64)
        n_unseen = unseen.sum(1, keepdim=True).clamp(min=1.0)
        cum = unseen.cumsum(1)  # cum[:, c] = cartes inconnues <= c
        cum_bh = (unseen * sim.k["bh"].to(f64)).cumsum(1)
        kc, low, ends = _targets(sim, games)
        last = ends.gather(1, kc)
        between = cum[:, :MAX_CARD] - cum.gather(1, last)  # inconnues strictement entre la fin de rangée et la carte
        bh_between = cum_bh[:, :MAX_CARD] - cum_bh.gather(1, last)
        p = between / n_unseen
        avg_bh = torch.where(between > 0, bh_between / between.clamp(min=1.0), 1.0)
        pens = sim.row_penalties(games).to(f64)
        length = sim.rlen[games].gather(1, kc)
        penalty = pens.gather(1, kc)
        opponents = sim.P - 1
        cost = torch.zeros_like(p)
        for x in range(opponents + 1):  # x cartes adverses posées avant la nôtre sur cette rangée
            prob = comb(opponents, x) * p**x * (1 - p) ** (opponents - x)
            cost = cost + torch.where(length >= ROW_LIMIT, prob * penalty, 0.0)
            over = length >= ROW_LIMIT
            length = torch.where(over, 1, length + 1)
            penalty = torch.where(over, avg_bh, penalty + avg_bh)
        return torch.where(low, pens.min(1, keepdim=True).values, cost)

    def cards(self, sim: Sim, games: torch.Tensor, players: torch.Tensor) -> torch.Tensor:
        cost = self.card_costs(sim, games, players)
        kc, low, ends = _targets(sim, games)
        cards = sim.k["cards"][None, :]
        gap = torch.where(low, _GAP_LOW, cards - ends.gather(1, kc))
        # min sur (coût arrondi au centième, écart), puis la plus petite carte (ordre de la main).
        key = torch.round(cost * 100) * 1e6 + gap.to(torch.float64) * 1e3 + cards
        key = key.masked_fill(~sim.hand[games, players, 1:], float("inf"))
        return key.argmin(1) + 1

    def rows(self, sim: Sim, games: torch.Tensor, players: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
        return cheapest_rows(sim, games)


class SimRandom:
    name = "random"

    def __init__(self, generator: torch.Generator | None = None) -> None:
        self.gen = generator

    def cards(self, sim: Sim, games: torch.Tensor, players: torch.Tensor) -> torch.Tensor:
        u = torch.rand(games.numel(), MAX_CARD, generator=self.gen).to(sim.device)
        return u.masked_fill(~sim.hand[games, players, 1:], 2.0).argmin(1) + 1

    def rows(self, sim: Sim, games: torch.Tensor, players: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
        return torch.randint(N_ROWS, (games.numel(),), generator=self.gen).to(sim.device)


class SimNet:
    """Réseau figé : tire sa décision selon sa politique, ou prend la plus probable (greedy)."""

    def __init__(self, model: PolicyValueNet, greedy: bool = False, chunk: int = 16384) -> None:
        self.model = model
        self.greedy = greedy
        self.chunk = chunk
        self.name = "rl"

    @torch.no_grad()
    def _actions(self, sim: Sim, games, players, pending=None) -> torch.Tensor:
        out = []
        for lo in range(0, games.numel(), self.chunk):
            sl = slice(lo, lo + self.chunk)
            obs, mask = sim.encode(games[sl], players[sl], None if pending is None else pending[sl])
            logits, _ = self.model(obs, mask)
            if self.greedy:
                out.append(logits.argmax(1))
            else:
                out.append(torch.distributions.Categorical(logits=logits).sample())
        return torch.cat(out)

    def cards(self, sim: Sim, games: torch.Tensor, players: torch.Tensor) -> torch.Tensor:
        return self._actions(sim, games, players) + 1

    def rows(self, sim: Sim, games: torch.Tensor, players: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
        return self._actions(sim, games, players, pending) - ROW_ACTION


def sim_actor(actor, generator: torch.Generator | None = None, greedy: bool = False):
    """Version « par lots » d'un joueur : réseau, joueur de référence (objet ou nom)."""
    if isinstance(actor, PolicyValueNet):
        return SimNet(actor, greedy=greedy)
    name = actor if isinstance(actor, str) else getattr(actor, "name", None)
    if name == "counting":
        return SimCounting()
    if name == "smallest_gap":
        return SimSmallestGap()
    if name == "random":
        return SimRandom(generator)
    raise ValueError(f"Pas de version par lots pour le joueur {actor!r}")
