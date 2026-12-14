"""Collecte d'expérience : de nombreuses manches jouées en parallèle.

À chaque manche, chaque siège est occupé soit par l'apprenant (le réseau en cours
d'entraînement, dont on enregistre les décisions), soit par un adversaire tiré du
« pool » : joueurs heuristiques ou anciennes versions figées du réseau.

Récompense : -(têtes ramassées) × reward_scale, attribuée à la dernière décision
du joueur avant qu'il ne ramasse (la carte jouée, ou le choix de rangée).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence, Union

import numpy as np
import torch

from agents import Agent
from engine import HAND_SIZE, CardsRevealed, DeckMode, Game, GameConfig, Phase, RowTaken

from .encoding import decode, encode
from .model import PolicyValueNet

LEARNER = "learner"
Actor = Union[str, PolicyValueNet, Agent]  # LEARNER, réseau figé, ou joueur heuristique


@dataclass
class RolloutConfig:
    games: int = 256  # manches jouées en parallèle par itération
    players: Sequence[int] = (4,)
    modes: Sequence[DeckMode] = (DeckMode.REDUCED, DeckMode.FULL)
    self_play_prob: float = 0.5  # probabilité qu'un siège soit tenu par l'apprenant
    reward_scale: float = 0.1


@dataclass
class Trajectory:
    obs: list[np.ndarray] = field(default_factory=list)
    mask: list[np.ndarray] = field(default_factory=list)
    action: list[int] = field(default_factory=list)
    logp: list[float] = field(default_factory=list)
    value: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)


@dataclass
class RolloutStats:
    learner_rounds: int = 0
    learner_penalty: int = 0
    samples: int = 0
    # Diagnostic : d'où viennent les pénalités de l'apprenant ?
    penalty_sixth: int = 0  # en posant la 6e carte d'une rangée
    penalty_lowest: int = 0  # en jouant une carte plus basse que toutes les rangées
    takes_sixth: int = 0
    takes_lowest: int = 0
    penalty_by_turn: list[int] = field(default_factory=lambda: [0] * HAND_SIZE)

    @property
    def mean_penalty(self) -> float:
        return self.learner_penalty / max(self.learner_rounds, 1)

    def as_dict(self) -> dict:
        n = max(self.learner_rounds, 1)
        return {
            "train_penalty": round(self.mean_penalty, 3),
            "penalty_sixth": round(self.penalty_sixth / n, 3),
            "penalty_lowest": round(self.penalty_lowest / n, 3),
            "takes_sixth": round(self.takes_sixth / n, 3),
            "takes_lowest": round(self.takes_lowest / n, 3),
            "penalty_by_turn": [round(x / n, 3) for x in self.penalty_by_turn],
        }


@torch.no_grad()
def _infer(model: PolicyValueNet, obs: list[np.ndarray], masks: list[np.ndarray], device):
    o = torch.from_numpy(np.stack(obs)).to(device)
    m = torch.from_numpy(np.stack(masks)).to(device)
    logits, values = model(o, m)
    dist = torch.distributions.Categorical(logits=logits)
    actions = dist.sample()
    return (
        actions.cpu().numpy(),
        dist.log_prob(actions).cpu().numpy(),
        values.cpu().numpy(),
    )


def collect(
    model: PolicyValueNet,
    opponents: Sequence[Actor],
    cfg: RolloutConfig,
    rng: random.Random,
    device: torch.device | str,
) -> tuple[list[Trajectory], RolloutStats]:
    model.eval()
    games: list[Game] = []
    seats: list[list[Actor]] = []
    for _ in range(cfg.games):
        n = rng.choice(list(cfg.players))
        mode = rng.choice(list(cfg.modes))
        games.append(Game(GameConfig(n_players=n, mode=mode, max_rounds=1), seed=rng.getrandbits(32)))
        actors: list[Actor] = [
            LEARNER if (not opponents or rng.random() < cfg.self_play_prob) else rng.choice(opponents)
            for _ in range(n)
        ]
        if LEARNER not in actors:
            actors[rng.randrange(n)] = LEARNER
        for a in actors:
            if not isinstance(a, (str, PolicyValueNet)):
                a.new_game()
        seats.append(actors)

    trajs = {(g, p): Trajectory() for g, s in enumerate(seats) for p, a in enumerate(s) if a == LEARNER}
    last_penalty = {k: 0 for k in trajs}
    active = list(range(len(games)))

    while active:
        # 1. Qui doit décider ? On regroupe les demandes par réseau pour les traiter en lot.
        requests: dict[int, tuple[PolicyValueNet, list]] = {}
        decisions: dict[int, dict[int, int]] = {g: {} for g in active}
        for g in active:
            game = games[g]
            if game.phase == Phase.CHOOSE_CARDS:
                deciders = range(game.n_players)
            else:
                deciders = [game.pending_choice[0]]  # type: ignore[index]
            for p in deciders:
                actor = seats[g][p]
                view = game.view(p)
                if isinstance(actor, (str, PolicyValueNet)):
                    net = model if actor == LEARNER else actor
                    obs, mask, order = encode(view)
                    requests.setdefault(id(net), (net, []))[1].append((g, p, obs, mask, order))
                elif game.phase == Phase.CHOOSE_CARDS:
                    decisions[g][p] = actor.choose_card(view)
                else:
                    decisions[g][p] = actor.choose_row(view)

        # 2. Inférence par lot.
        for net, reqs in requests.values():
            actions, logps, values = _infer(net, [r[2] for r in reqs], [r[3] for r in reqs], device)
            for (g, p, obs, mask, order), a, lp, v in zip(reqs, actions, logps, values):
                decisions[g][p] = decode(int(a), order)[1]
                if seats[g][p] == LEARNER:
                    t = trajs[(g, p)]
                    t.obs.append(obs)
                    t.mask.append(mask)
                    t.action.append(int(a))
                    t.logp.append(float(lp))
                    t.value.append(float(v))
                    t.reward.append(0.0)

        # 3. Application dans le moteur, puis récompenses.
        still_active = []
        for g in active:
            game = games[g]
            if game.phase == Phase.CHOOSE_CARDS:
                game.submit_cards(decisions[g])
            else:
                player = game.pending_choice[0]  # type: ignore[index]
                game.choose_row(player, decisions[g][player])
            for p, actor in enumerate(seats[g]):
                if actor != LEARNER:
                    continue
                pen = game.round_penalties[p]
                delta = pen - last_penalty[(g, p)]
                if delta:
                    trajs[(g, p)].reward[-1] -= delta * cfg.reward_scale
                    last_penalty[(g, p)] = pen
            if game.phase in (Phase.CHOOSE_CARDS, Phase.CHOOSE_ROW):
                still_active.append(g)
        active = still_active

    stats = RolloutStats()
    for (g, p), t in trajs.items():
        stats.learner_rounds += 1
        stats.learner_penalty += games[g].round_penalties[p]
        stats.samples += len(t.action)
    for g, game in enumerate(games):
        learners = {p for p, a in enumerate(seats[g]) if a == LEARNER}
        turn = 0
        for event in game.events:
            if isinstance(event, CardsRevealed):
                turn = event.turn
            elif isinstance(event, RowTaken) and event.player in learners:
                stats.penalty_by_turn[turn] += event.penalty
                if event.reason == "sixth":
                    stats.penalty_sixth += event.penalty
                    stats.takes_sixth += 1
                else:
                    stats.penalty_lowest += event.penalty
                    stats.takes_lowest += 1
    return list(trajs.values()), stats
