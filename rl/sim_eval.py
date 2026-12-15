"""Évaluation en format duplicate sur le simulateur par lots : `evaluation.run_benchmark`, en lots.

Mêmes donnes que le moteur de référence (les mélanges de `Game(config, seed=donne)` sont
reproduits par `engine_shuffle_keys`), réseau joué en greedy comme `RLAgent`, adversaires
`counting` / `smallest_gap` identiques à leur version de référence : les résultats sont ceux
de `run_benchmark` sur les mêmes donnes, toutes les parties (donnes × sièges) jouées ensemble.
"""

from __future__ import annotations

import random

import torch

from engine import HAND_SIZE, DeckMode
from evaluation.benchmark import BenchmarkResult, GameRecord, summarize

from .model import PolicyValueNet
from .sim import Sim, engine_shuffle_keys
from .sim_agents import SimNet, sim_actor


@torch.no_grad()
def benchmark_sim(
    model: PolicyValueNet,
    opponent: str = "counting",
    n_players: int = 4,
    mode: str = "reduced",
    deals: int = 200,
    target: int = 66,
    seed: int = 1_000_000,
    device: torch.device | str = "cpu",
    candidate: str = "rl",
) -> BenchmarkResult:
    """Le réseau (greedy) contre n-1 `opponent`, à chaque siège de chaque donne."""
    device = torch.device(device)
    model.eval()
    P = n_players
    B = deals * P  # partie b : donne b // P, réseau au siège b % P
    sim = Sim(B, P, mode, target_score=target, device=device, deal=False)
    rngs = [random.Random(seed + d) for d in range(deals)]
    cache: list[list[torch.Tensor]] = [[] for _ in range(deals)]

    def deal(games: torch.Tensor) -> None:
        if not games.numel():
            return
        keys = []
        for g, r in zip(games.tolist(), (sim.round_index[games] + 1).tolist()):
            d = g // P
            while len(cache[d]) <= r:
                cache[d].append(engine_shuffle_keys(rngs[d], DeckMode(mode), P))
            keys.append(cache[d][r])
        sim.deal(games, torch.stack(keys).to(device))

    everyone = torch.arange(B, device=device)
    deal(everyone)
    is_candidate = torch.arange(P, device=device)[None, :] == (everyone % P)[:, None]
    actors = (SimNet(model, greedy=True), sim_actor(opponent))

    def decide(games, players, pending=None):
        out = torch.empty(games.numel(), dtype=torch.long, device=device)
        cand = is_candidate[games, players]
        for k, actor in enumerate(actors):
            sel = (cand if k == 0 else ~cand).nonzero().squeeze(1)
            if sel.numel():
                g, p = games[sel], players[sel]
                out[sel] = actor.cards(sim, g, p) if pending is None else actor.rows(sim, g, p, pending[sel])
        return out

    active = everyone
    while active.numel():
        m = active.numel()
        gs = active.repeat_interleave(P)
        ps = torch.arange(P, device=device).repeat(m)
        sim.play(decide(gs, ps).view(m, P), active, decide)
        ended = active[sim.turn[active] >= HAND_SIZE]
        if ended.numel():
            over = sim.game_over[ended]
            deal(ended[~over])
            active = active[~torch.isin(active, ended[over])]

    scores = sim.scores.tolist()
    rounds = (sim.round_index + 1).tolist()
    results = []
    for d in range(deals):
        records = []
        for seat in range(P):
            b = d * P + seat
            sc = scores[b]
            best = min(sc)
            n_best = sum(s == best for s in sc)
            better = sum(s < sc[seat] for s in sc)
            ties = sum(s == sc[seat] for s in sc)
            records.append(GameRecord(
                deal=seed + d,
                seat=seat,
                win=1 / n_best if sc[seat] == best else 0.0,
                rank=better + (ties + 1) / 2,
                score=sc[seat],
                opp_mean_score=(sum(sc) - sc[seat]) / (P - 1),
                rounds=rounds[b],
                heads_per_round=sc[seat] / rounds[b],
            ))
        results.append(records)
    return summarize(candidate, opponent, P, mode, target, results)
