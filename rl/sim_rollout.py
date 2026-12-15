"""Collecte d'expérience sur le simulateur par lots (CPU ou GPU) : même contenu que `rollout.collect`.

Toutes les parties d'un même nombre de joueurs avancent ensemble, tour par tour, dans un `Sim` ;
les décisions de chaque joueur (apprenant, réseaux figés, joueurs à règles) sont prises en lot.
Mêmes sièges, mêmes récompenses, au même moment que `rollout.collect` (voir son en-tête) :
les têtes ramassées sont créditées à la dernière décision de chaque apprenant, y compris au
milieu d'un tour, juste avant qu'il choisisse une rangée.

Les décisions de l'apprenant sont gardées sous forme d'états compacts (~250 octets au lieu
d'une observation de 8 Ko) : `StateStore.encode` reconstruit observations et masques à la
demande, pendant la mise à jour PPO. On peut ainsi garder des centaines de milliers de
décisions sur une carte graphique ordinaire.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from engine import HAND_SIZE, DeckMode, deck_cards

from .encoding import N_ACTIONS, OBS_SIZE, ROW_ACTION
from .model import PolicyValueNet
from .ppo import PPOConfig
from .rollout import RolloutConfig, RolloutStats
from .sim import C, Sim, _const
from .sim_agents import sim_actor

LEARNER = -1  # identifiant d'acteur de l'apprenant dans `actor`


class StateStore:
    """États des décisions de l'apprenant pour un nombre de joueurs P donné."""

    FIELDS = ("hand", "seen", "full", "rows", "rlen", "scores", "turn", "round_index", "pending", "player")

    def __init__(self, n_players: int, target_score: int, device: torch.device) -> None:
        self.P = n_players
        self.target_score = target_score
        self.device = device
        self._chunks: dict[str, list[torch.Tensor]] = {f: [] for f in self.FIELDS}
        self.data: dict[str, torch.Tensor] = {}
        decks = {}
        for mode in DeckMode:
            d = torch.zeros(C, dtype=torch.bool, device=device)
            d[deck_cards(mode, n_players)] = True
            decks[mode] = d
        self._deck_full, self._deck_reduced = decks[DeckMode.FULL], decks[DeckMode.REDUCED]

    def add(self, sim: Sim, games: torch.Tensor, players: torch.Tensor, pending: torch.Tensor | None) -> None:
        c = self._chunks
        c["hand"].append(sim.hand[games, players])
        c["seen"].append(sim.seen[games])
        c["full"].append(sim.full[games])
        c["rows"].append(sim.rows[games].to(torch.uint8))
        c["rlen"].append(sim.rlen[games].to(torch.uint8))
        c["scores"].append(sim.scores[games].to(torch.int16))
        c["turn"].append(sim.turn[games].to(torch.uint8))
        c["round_index"].append(sim.round_index[games].to(torch.int16))
        c["pending"].append(
            torch.zeros_like(games, dtype=torch.uint8) if pending is None else pending.to(torch.uint8)
        )
        c["player"].append(players.to(torch.uint8))

    def finish(self) -> "StateStore":
        self.data = {f: torch.cat(v) for f, v in self._chunks.items() if v}
        self._chunks = {f: [] for f in self.FIELDS}
        return self

    def __len__(self) -> int:
        return int(self.data["player"].shape[0]) if self.data else 0

    def encode(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Observations et masques des décisions `idx`, identiques à ceux vus pendant la collecte."""
        d = {f: v[idx] for f, v in self.data.items()}
        n = idx.numel()
        dev = self.device
        sim = Sim.__new__(Sim)
        sim.B, sim.P, sim.target_score, sim.device, sim.k = n, self.P, self.target_score, dev, _const(dev)
        sim.full = d["full"]
        sim.deck = torch.where(sim.full[:, None], self._deck_full, self._deck_reduced)
        player = d["player"].long()
        ar = torch.arange(n, device=dev)
        sim.hand = torch.zeros(n, self.P, C, dtype=torch.bool, device=dev)
        sim.hand[ar, player] = d["hand"]
        sim.seen = d["seen"]
        sim.rows = d["rows"].long()
        sim.rlen = d["rlen"].long()
        sim.scores = d["scores"].long()
        sim.turn = d["turn"].long()
        sim.round_index = d["round_index"].long()
        return sim.encode(ar, player, d["pending"].long())


class States:
    """Toutes les décisions d'une collecte (un `StateStore` par nombre de joueurs), indexées de 0 à N-1."""

    def __init__(self, stores: list[StateStore]) -> None:
        self.stores = [s for s in stores if len(s)]
        sizes = [len(s) for s in self.stores]
        self.offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        self.n = sum(sizes)

    def __len__(self) -> int:
        return self.n

    def encode(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.stores) == 1:
            return self.stores[0].encode(idx)
        obs = torch.empty(idx.numel(), OBS_SIZE, device=idx.device)
        mask = torch.empty(idx.numel(), N_ACTIONS, dtype=torch.bool, device=idx.device)
        for store, off in zip(self.stores, self.offsets):
            sel = ((idx >= off) & (idx < off + len(store))).nonzero().squeeze(1)
            if sel.numel():
                obs[sel], mask[sel] = store.encode(idx[sel] - off)
        return obs, mask


@dataclass
class SimRollout:
    states: States
    traj: torch.Tensor  # (N,) trajectoire (un siège d'apprenant dans une partie)
    action: torch.Tensor
    logp: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor

    def __len__(self) -> int:
        return int(self.action.shape[0])


class _Group:
    """Les parties d'un même nombre de joueurs, jouées ensemble jusqu'au bout."""

    def __init__(self, model, pool, cfg: RolloutConfig, sim: Sim, traj_base: int, stats: dict) -> None:
        self.model, self.pool, self.cfg, self.sim = model, pool, cfg, sim
        self.P, self.B, dev = sim.P, sim.B, sim.device
        self.dev = dev
        B, P = self.B, self.P
        learner = torch.rand(B, P, device=dev) < cfg.self_play_prob if pool else torch.ones(B, P, dtype=torch.bool, device=dev)
        none = (~learner.any(1)).nonzero().squeeze(1)
        learner[none, torch.randint(P, (none.numel(),), device=dev)] = True
        self.learner = learner
        self.actor = torch.where(learner, LEARNER, torch.randint(max(len(pool), 1), (B, P), device=dev))
        self.traj_base = traj_base
        self.store = StateStore(P, sim.target_score, dev)
        self.traj, self.action, self.logp, self.value = [], [], [], []
        self.n_dec = 0
        self.reward = torch.zeros(4096, device=dev)
        self.last_dec = torch.full((B, P), -1, dtype=torch.long, device=dev)
        self.totals = sim.total_penalties().clone()
        self.round_pen = torch.zeros(B, P, dtype=torch.long, device=dev)
        self.low_pen = torch.zeros(B, P, dtype=torch.long, device=dev)
        self.low_take = torch.zeros(B, P, dtype=torch.long, device=dev)
        self.s = stats

    # --- Décisions ---------------------------------------------------------------------------

    @torch.no_grad()
    def _learn(self, games: torch.Tensor, players: torch.Tensor, pending: torch.Tensor | None) -> torch.Tensor:
        """Décisions de l'apprenant (tirées selon sa politique), enregistrées pour PPO."""
        n = games.numel()
        actions = []
        for lo in range(0, n, 16384):
            sl = slice(lo, lo + 16384)
            obs, mask = self.sim.encode(games[sl], players[sl], None if pending is None else pending[sl])
            logits, values = self.model(obs, mask)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            actions.append(a)
            self.action.append(a)
            self.logp.append(dist.log_prob(a))
            self.value.append(values)
        self.store.add(self.sim, games, players, pending)
        self.traj.append(self.traj_base + games * self.P + players)
        self.last_dec[games, players] = torch.arange(self.n_dec, self.n_dec + n, device=self.dev)
        self.n_dec += n
        if self.n_dec > self.reward.numel():
            grow = max(self.reward.numel(), self.n_dec - self.reward.numel())
            self.reward = torch.cat([self.reward, torch.zeros(grow, device=self.dev)])
        return torch.cat(actions)

    def _decide(self, games, players, pending=None) -> torch.Tensor:
        """Carte (pending=None) ou rangée triée (pending = cartes trop basses) de chaque demande."""
        aid = self.actor[games, players]
        out = torch.empty(games.numel(), dtype=torch.long, device=self.dev)
        sel = (aid == LEARNER).nonzero().squeeze(1)
        if sel.numel():
            a = self._learn(games[sel], players[sel], None if pending is None else pending[sel])
            out[sel] = a + 1 if pending is None else a - ROW_ACTION
        for k, actor in enumerate(self.pool):
            sel = (aid == k).nonzero().squeeze(1)
            if sel.numel():
                g, p = games[sel], players[sel]
                out[sel] = actor.cards(self.sim, g, p) if pending is None else actor.rows(self.sim, g, p, pending[sel])
        return out

    # --- Récompenses ---------------------------------------------------------------------------

    def _flush(self, games: torch.Tensor) -> None:
        """Têtes ramassées depuis le dernier crédit -> récompense de la dernière décision de chaque apprenant."""
        new = self.sim.total_penalties()[games]
        d = (new - self.totals[games]).float()
        self.totals[games] = new
        if self.cfg.reward == "relative":
            r = -(d - (d.sum(1, keepdim=True) - d) / (self.P - 1))
        else:
            r = -d
        m = self.learner[games] & (r != 0)
        if bool(m.any()):
            self.reward.index_add_(0, self.last_dec[games][m], r[m] * self.cfg.reward_scale)

    def _choose_rows(self, games, players, cards) -> torch.Tensor:
        self._flush(games)  # comme le moteur : les têtes déjà prises ce tour vont à la décision précédente
        rows = self._decide(games, players, cards)
        pen = self.sim.row_penalties(games).gather(1, rows[:, None]).squeeze(1)
        self.low_pen.index_put_((games, players), pen, accumulate=True)
        self.low_take.index_put_((games, players), torch.ones_like(pen), accumulate=True)
        return rows

    # --- Partie -----------------------------------------------------------------------------------

    def run(self) -> None:
        sim, P, s = self.sim, self.P, self.s
        active = torch.arange(self.B, device=self.dev)
        while active.numel():
            m = active.numel()
            gs = active.repeat_interleave(P)
            ps = torch.arange(P, device=self.dev).repeat(m)
            cards = self._decide(gs, ps).view(m, P)
            before = sim.total_penalties()[active].clone()
            turn = sim.turn[active]
            sim.play(cards, active, self._choose_rows)
            self._flush(active)

            d = sim.total_penalties()[active] - before
            L = self.learner[active]
            low_pen, low_take = self.low_pen[active], self.low_take[active]
            s["penalty_by_turn"].index_add_(0, turn, (d * L).sum(1))
            s["penalty_lowest"] += (low_pen * L).sum()
            s["takes_lowest"] += (low_take * L).sum()
            s["penalty_sixth"] += ((d - low_pen) * L).sum()
            s["takes_sixth"] += ((d > 0) & (low_take == 0) & L).sum()
            self.round_pen[active] += d
            self.low_pen[active] = 0
            self.low_take[active] = 0

            ended = active[sim.turn[active] >= HAND_SIZE]
            if ended.numel():
                Le = self.learner[ended]
                s["learner_rounds"] += Le.sum()
                s["learner_penalty"] += (self.round_pen[ended] * Le).sum()
                self.round_pen[ended] = 0
                if self.cfg.episode == "game":
                    over = sim.game_over[ended]
                    finished = ended[over]
                    sim.deal(ended[~over])
                    self._game_end(finished)
                else:
                    finished = ended
                active = active[~torch.isin(active, finished)]

    def _game_end(self, games: torch.Tensor) -> None:
        if not games.numel():
            return
        P, s = self.P, self.s
        scores = self.sim.scores[games].double()
        is_best = scores == scores.min(1, keepdim=True).values
        share = is_best.double() / is_best.sum(1, keepdim=True)
        L = self.learner[games]
        if self.cfg.win_bonus:
            r = (self.cfg.win_bonus * (share - 1 / P)).float()
            self.reward.index_add_(0, self.last_dec[games][L], r[L])
        s["learner_games"] += L.sum()
        s["learner_wins"] += (share * L).sum()
        s["chance_wins"] += L.sum() / P
        s["score_gap"] += ((scores - (scores.sum(1, keepdim=True) - scores) / (P - 1)) * L).sum()


def collect_sim(
    model: PolicyValueNet,
    opponents: Sequence,
    cfg: RolloutConfig,
    device: torch.device | str,
) -> tuple[SimRollout, RolloutStats]:
    """Joue cfg.games épisodes en lots ; opponents : réseaux figés et joueurs à règles (objets ou noms)."""
    device = torch.device(device)
    model.eval()
    pool = [sim_actor(o) for o in opponents]
    zero = lambda dt=torch.long: torch.zeros((), dtype=dt, device=device)  # noqa: E731
    stats = {
        "learner_rounds": zero(), "learner_penalty": zero(), "penalty_sixth": zero(), "penalty_lowest": zero(),
        "takes_sixth": zero(), "takes_lowest": zero(),
        "penalty_by_turn": torch.zeros(HAND_SIZE, dtype=torch.long, device=device),
        "learner_games": zero(), "learner_wins": zero(torch.float64), "chance_wins": zero(torch.float64),
        "score_gap": zero(torch.float64),
    }
    players = list(cfg.players)
    modes = [DeckMode(m) for m in cfg.modes]
    n_by_players = torch.bincount(torch.randint(len(players), (cfg.games,)), minlength=len(players)).tolist()
    groups = []
    traj_base = 0
    for P, n in zip(players, n_by_players):
        if not n:
            continue
        n_by_mode = torch.bincount(torch.randint(len(modes), (n,)), minlength=len(modes)).tolist()
        sims = [Sim(k, P, mode, target_score=cfg.target_score, device=device) for mode, k in zip(modes, n_by_mode) if k]
        group = _Group(model, pool, cfg, Sim.cat(sims), traj_base, stats)
        group.run()
        groups.append(group)
        traj_base += n * P

    cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0, device=device)  # noqa: E731
    roll = SimRollout(
        states=States([g.store.finish() for g in groups]),
        traj=cat([t for g in groups for t in g.traj]).long(),
        action=cat([a for g in groups for a in g.action]).long(),
        logp=cat([x for g in groups for x in g.logp]),
        value=cat([x for g in groups for x in g.value]),
        reward=cat([g.reward[: g.n_dec] for g in groups]),
    )
    out = RolloutStats()
    for key, v in stats.items():
        if key == "penalty_by_turn":
            out.penalty_by_turn = v.tolist()
        elif v.dtype == torch.float64:
            setattr(out, key, float(v))
        else:
            setattr(out, key, int(v))
    out.samples = len(roll)
    return roll, out


def gae_by_trajectory(
    traj: torch.Tensor, reward: torch.Tensor, value: torch.Tensor, gamma: float, lam: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`ppo.compute_gae` pour toutes les trajectoires à la fois (décisions dans l'ordre chronologique).

    Renvoie (avantages, retours, retour réellement obtenu) dans l'ordre des décisions.
    """
    n = traj.numel()
    dev = traj.device
    _, inv = torch.unique(traj, return_inverse=True)
    order = torch.sort(inv, stable=True).indices  # par trajectoire, chronologique dans chacune
    t = inv[order]
    counts = torch.bincount(t)
    starts = counts.cumsum(0) - counts
    pos = torch.arange(n, device=dev) - starts[t]
    T, L = counts.numel(), int(counts.max())
    R = torch.zeros(T, L, device=dev)
    V = torch.zeros(T, L, device=dev)
    valid = torch.zeros(T, L, dtype=torch.bool, device=dev)
    R[t, pos], V[t, pos], valid[t, pos] = reward[order].float(), value[order].float(), True
    adv = torch.zeros(T, L, device=dev)
    outcome = torch.zeros(T, L, device=dev)
    running = torch.zeros(T, device=dev)
    future = torch.zeros(T, device=dev)
    next_v = torch.zeros(T, device=dev)
    for col in reversed(range(L)):
        v = valid[:, col]
        delta = R[:, col] + gamma * next_v - V[:, col]
        running = torch.where(v, delta + gamma * lam * running, 0.0)
        future = torch.where(v, R[:, col] + future, 0.0)
        adv[:, col], outcome[:, col] = running, future
        next_v = torch.where(v, V[:, col], 0.0)
    adv_flat = torch.empty(n, device=dev)
    out_flat = torch.empty(n, device=dev)
    adv_flat[order] = adv[t, pos]
    out_flat[order] = outcome[t, pos]
    return adv_flat, adv_flat + value.float(), out_flat


def build_batch_sim(roll: SimRollout, cfg: PPOConfig) -> dict:
    """Lot PPO : comme `ppo.build_batch`, mais les observations sont reconstruites à la demande."""
    adv, ret, outcome = gae_by_trajectory(roll.traj, roll.reward, roll.value, cfg.gamma, cfg.lam)
    return {
        "states": roll.states,
        "action": roll.action,
        "logp": roll.logp.float(),
        "adv": adv,
        "ret": ret,
        "value": roll.value.float(),
        "outcome": outcome,
    }
