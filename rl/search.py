"""Conseiller qui simule avant de jouer (Monte Carlo à mains tirées + réseau).

Pour une décision de carte :
1. le réseau présélectionne les top_k cartes les plus probables ;
2. on tire `samples` répartitions plausibles des cartes inconnues entre les adversaires
   (uniquement à partir de l'information visible : utilisable en vraie partie) ;
3. pour chaque répartition et chaque carte candidate, on simule `horizon` tours : le joueur
   joue la candidate puis suit le réseau, les adversaires suivent le réseau (tirage aléatoire) ;
4. au bout de l'horizon, la tête « valeur » du réseau estime la suite ;
5. on retient la carte au meilleur retour moyen. Toutes les candidates sont comparées sur les
   MÊMES répartitions et les mêmes tirages (nombres aléatoires communs) : moins de bruit ;
6. garde-fou : on ne s'écarte du premier choix du réseau que si le gain est net, c'est-à-dire
   si l'écart apparié dépasse `margin` erreurs types (margin=0 : meilleure moyenne, sans garde-fou).

Le retour est mesuré comme pendant l'entraînement du modèle (récompense absolue ou relative,
bonus de victoire), sinon la valeur du réseau et les récompenses simulées ne seraient pas comparables.
Le choix de rangée (carte trop basse) reste confié au réseau.

Les simulations tournent sur le simulateur par lots (`rl.sim`, impl="sim") : toutes les
répartitions × candidates avancent ensemble. impl="ref" garde l'ancienne version, une partie
`engine.Game` par simulation (référence, beaucoup plus lente).

oracle=True (mesure uniquement, jamais en vraie partie) : au lieu de tirer les mains adverses,
le conseiller utilise les vraies, fournies par l'arène dans `true_hands` avant chaque décision.

belief=T > 0 (déduction des mains) : on tire `proposals` fois plus de répartitions que nécessaire,
chacune pondérée par la vraisemblance des cartes que les adversaires ont déjà jouées dans la manche
(probabilité que le réseau, à leur place et avec cette main, joue exactement ces cartes), adoucie
par la température T ; puis on retire `samples` répartitions selon ces poids. Seule l'information
publique (historique de la manche) est utilisée.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from engine import Game, GameConfig, Phase, PlayerView

from .encoding import N_ACTIONS, ROW_ACTION, decode, encode_batch
from .model import PolicyValueNet, load_checkpoint
from .sim import C, Sim


@dataclass
class CardAnalysis:
    card: int
    prior: float  # probabilité donnée par le réseau seul
    value: float  # retour moyen estimé (unités de récompense)
    heads: float  # même chose convertie en têtes (négatif = perte)
    std_err: float  # erreur type de value
    gain: float = 0.0  # écart moyen avec le premier choix du réseau (mêmes simulations)
    gain_err: float = 0.0  # erreur type de cet écart apparié


class SearchAgent:
    def __init__(
        self,
        model: PolicyValueNet,
        meta: dict | None = None,
        samples: int = 32,
        top_k: int = 5,
        horizon: int = 3,
        margin: float = 0.0,
        name: str = "search",
        seed: int | None = 0,
        device: str = "cpu",
        impl: str = "sim",
        oracle: bool = False,
        max_views: int = 1024,
        chunk: int = 32768,
        belief: float = 0.0,
        proposals: int = 8,
    ) -> None:
        if impl not in ("sim", "ref"):
            raise ValueError(f"impl inconnue : {impl}")
        self.model = model.to(device).eval()
        meta = meta or {}
        self.episode = meta.get("episode", "round")
        self.reward = meta.get("reward", "absolute")
        self.win_bonus = meta.get("win_bonus", 0.0)
        self.reward_scale = meta.get("reward_scale", 0.1)
        self.samples = samples
        self.top_k = top_k
        self.horizon = horizon
        self.margin = margin
        self.name = name
        self.device = device
        self.rng = random.Random(seed)
        self.impl = impl
        self.oracle = bool(oracle)
        self.max_views = max_views  # décisions simulées ensemble au plus
        self.belief = belief  # température de la déduction des mains (0 : tirage uniforme)
        self.proposals = proposals
        self.last_belief: list[dict] = []  # diagnostic de la dernière déduction (une entrée par vue)
        self.chunk = chunk  # vues encodées ensemble au plus (mémoire)
        self.true_hands: list[list[int]] | None = None  # oracle : vraies mains, fournies par l'arène

    @classmethod
    def from_checkpoint(cls, path: str | Path, **kwargs) -> "SearchAgent":
        model, meta = load_checkpoint(path, kwargs.get("device", "cpu"))
        kwargs.setdefault("name", f"search:{Path(path).parent.name}")
        return cls(model, meta, **kwargs)

    def new_game(self) -> None:
        pass

    # --- Réseau -------------------------------------------------------------------------

    @torch.no_grad()
    def _forward(self, views: list[PlayerView]):
        obs, mask, orders = encode_batch(views)
        logits, values = self.model(torch.from_numpy(obs).to(self.device), torch.from_numpy(mask).to(self.device))
        return logits, values.cpu().numpy(), orders

    def _sample_actions(self, views: list[PlayerView], uniforms: list[float]) -> list[int]:
        """Tirage par inversion de la fonction de répartition : un même nombre uniforme donne
        la même décision dans des situations identiques (nombres aléatoires communs)."""
        if not views:
            return []
        logits, _, orders = self._forward(views)
        cdf = torch.softmax(logits, dim=-1).cumsum(dim=-1).cpu().numpy()
        out = []
        for row, u, order in zip(cdf, uniforms, orders):
            a = int(np.searchsorted(row, u * row[-1], side="right"))
            out.append(decode(min(a, len(row) - 1), order)[1])
        return out

    def policy(self, view: PlayerView) -> dict[int, float]:
        logits, _, order = self._forward([view])
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        return {decode(int(a), order[0])[1]: float(probs[a]) for a in np.flatnonzero(probs > 0)}

    # --- Simulation ---------------------------------------------------------------------

    def _determinize(self, view: PlayerView, seed: int) -> Game:
        """Une partie complète cohérente avec ce que voit le joueur (mains adverses tirées au hasard)."""
        pool = sorted(view.unseen)
        self.rng.shuffle(pool)
        h = len(view.hand)
        if len(pool) < h * (view.n_players - 1):
            raise ValueError(
                f"État incohérent : {len(pool)} cartes inconnues pour {view.n_players - 1} mains de {h} cartes"
            )
        hands, k = [], 0
        for p in range(view.n_players):
            if p == view.player:
                hands.append(list(view.hand))
            else:
                hands.append(pool[k : k + h])
                k += h
        config = GameConfig(n_players=view.n_players, mode=view.mode, target_score=view.target_score)
        return Game.from_state(
            config,
            hands,
            [list(r) for r in view.rows],
            view.seen,
            list(view.scores),
            list(view.round_penalties),
            view.turn,
            view.round_index,
            seed=seed,
        )

    def _reward(self, deltas: list[int], player: int) -> float:
        if self.reward == "relative":
            others = (sum(deltas) - deltas[player]) / (len(deltas) - 1)
            return -(deltas[player] - others) * self.reward_scale
        return -deltas[player] * self.reward_scale

    def analyze(self, view: PlayerView) -> list[CardAnalysis]:
        """Évalue les cartes candidates ; trié de la meilleure à la moins bonne."""
        if self.impl == "sim":
            return self.analyze_many([view])[0]
        prior = self.policy(view)
        candidates = sorted(prior, key=prior.get, reverse=True)[: self.top_k]
        returns = self._returns_ref(view, candidates)
        return self._summarize(returns.reshape(self.samples, len(candidates)), candidates, prior)

    def analyze_many(self, views: list[PlayerView], true_hands: list | None = None) -> list[list[CardAnalysis]]:
        """Plusieurs décisions d'un coup : toutes leurs simulations avancent dans un seul lot
        (c'est ce qui rend le GPU rentable). true_hands : vraies mains par vue (oracle)."""
        if not views:
            return []
        logits, _, orders = self._forward(views)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        priors = [{decode(int(a), o)[1]: float(pr[a]) for a in np.flatnonzero(pr > 0)} for pr, o in zip(probs, orders)]
        cands = [sorted(pr, key=pr.get, reverse=True)[: self.top_k] for pr in priors]
        out: list[list[CardAnalysis] | None] = [None] * len(views)
        by_players: dict[int, list[int]] = {}
        for i, v in enumerate(views):
            by_players.setdefault(v.n_players, []).append(i)
        for group in by_players.values():
            for lo in range(0, len(group), self.max_views):
                chunk = group[lo : lo + self.max_views]
                returns = self._returns_sim(
                    [views[i] for i in chunk],
                    [cands[i] for i in chunk],
                    [true_hands[i] for i in chunk] if true_hands is not None else None,
                )
                for i, r in zip(chunk, returns):
                    out[i] = self._summarize(r[:, : len(cands[i])], cands[i], priors[i])
        return out  # type: ignore[return-value]

    def choose_cards(self, views: list[PlayerView], true_hands: list | None = None) -> list[int]:
        """Version par lots de choose_card (arène par lots)."""
        cards: list[int | None] = [v.hand[0] if len(v.hand) == 1 else None for v in views]
        todo = [i for i, c in enumerate(cards) if c is None]
        analyses = self.analyze_many([views[i] for i in todo], [true_hands[i] for i in todo] if true_hands else None)
        for i, a in zip(todo, analyses):
            cards[i] = self.pick(a)
        return cards  # type: ignore[return-value]

    # --- Simulation par lots --------------------------------------------------------------

    def _sample_hands(self, view: PlayerView, gen: torch.Generator, true_hands=None, count: int | None = None) -> torch.Tensor:
        """(count, n_players, h) : mains plausibles (tirage uniforme), la vraie main du joueur à sa place."""
        n, h, me = view.n_players, len(view.hand), view.player
        count = count or self.samples
        if self.oracle:
            true_hands = true_hands if true_hands is not None else self.true_hands
            if true_hands is None or sorted(true_hands[me]) != sorted(view.hand):
                raise ValueError("Conseiller oracle : vraies mains absentes ou périmées")
            hands = torch.tensor([sorted(x) for x in true_hands])
            return hands.expand(count, n, h)
        pool = torch.tensor(sorted(view.unseen), dtype=torch.long)
        need = h * (n - 1)
        if len(pool) < need:
            raise ValueError(f"État incohérent : {len(pool)} cartes inconnues pour {n - 1} mains de {h} cartes")
        perm = torch.rand(count, len(pool), generator=gen).argsort(dim=1)[:, :need]
        opp = pool[perm].view(count, n - 1, h)
        mine = torch.tensor(sorted(view.hand)).expand(count, 1, h)
        return torch.cat([opp[:, :me], mine, opp[:, me:]], dim=1)

    @torch.no_grad()
    def _belief_hands(self, views: list[PlayerView], gen: torch.Generator) -> list[torch.Tensor]:
        """Déduction des mains : tirages pondérés par la vraisemblance des cartes déjà jouées."""
        dev = torch.device(self.device)
        M, S = self.samples * self.proposals, self.samples
        props = [self._sample_hands(v, gen, count=M) for v in views]
        logw = [torch.zeros(M, device=dev) for _ in views]
        jobs = []  # (vue, état au début d'un tour passé, cartes jouées à ce tour)
        for i, v in enumerate(views):
            if not v.history:
                continue
            played = torch.tensor([cards for _, cards in v.history])  # (tours, joueurs)
            for t in range(len(v.history)):
                later = played[t:]  # cartes jouées à partir du tour t : encore en main au tour t
                hands_t = torch.cat([props[i], later.T[None].expand(M, -1, -1)], dim=2)
                view_t = replace(
                    v,
                    hand=tuple(sorted(v.hand + tuple(later[:, v.player].tolist()))),
                    rows=v.history[t][0],
                    seen=v.seen - frozenset(later.flatten().tolist()),
                    turn=t,
                    phase=Phase.CHOOSE_CARDS,
                    pending_card=None,
                    history=v.history[:t],
                )
                jobs.append((i, view_t, hands_t, played[t]))
        budget = max(1, self.chunk // max(M, 1))  # nombre d'états passés encodés ensemble
        for lo in range(0, len(jobs), budget):
            part = jobs[lo : lo + budget]
            sim = Sim.cat([Sim.from_view(vt, ht, dev) for _, vt, ht, _ in part])
            n = sim.P
            opp = [[p for p in range(n) if p != vt.player] for _, vt, _, _ in part]
            games = torch.cat([torch.arange(M, device=dev).repeat_interleave(len(o)) + k * M for k, o in enumerate(opp)])
            players = torch.cat([torch.tensor(o, device=dev).repeat(M) for o in opp])
            acts = torch.cat([cards.to(dev)[torch.tensor(o, device=dev)].repeat(M) - 1 for (_, _, _, cards), o in zip(part, opp)])
            obs, mask = sim.encode(games, players)
            logits, _ = self.model(obs, mask)
            lp = torch.log_softmax(logits, dim=-1).gather(1, acts[:, None]).squeeze(1)
            off = 0
            for (i, _, _, _), o in zip(part, opp):
                size = M * len(o)
                logw[i] += lp[off : off + size].view(M, len(o)).sum(1)
                off += size
        out = []
        self.last_belief = []
        for i, v in enumerate(views):
            w = torch.softmax(logw[i] / self.belief, dim=0)
            pick = torch.multinomial(w.cpu(), S, replacement=True, generator=gen)
            out.append(props[i][pick])
            self.last_belief.append({"ess": float(1.0 / (w**2).sum()), "logw": logw[i].cpu(), "proposals": props[i]})
        return out

    @torch.no_grad()
    def _sample_sim(self, sim: Sim, games, players, u, pending=None) -> torch.Tensor:
        """Action du réseau par inversion de la fonction de répartition (nombres aléatoires communs).
        Par morceaux, pour borner la mémoire sur les très gros lots."""
        out = []
        for lo in range(0, games.numel(), self.chunk):
            sl = slice(lo, lo + self.chunk)
            obs, mask = sim.encode(games[sl], players[sl], None if pending is None else pending[sl])
            logits, _ = self.model(obs, mask)
            cdf = torch.softmax(logits, dim=-1).cumsum(dim=-1)
            total = cdf[:, -1:]
            x = torch.minimum(u[sl, None].to(cdf.dtype) * total, total * (1 - 1e-6))
            out.append(torch.searchsorted(cdf, x, right=True).squeeze(1).clamp(max=N_ACTIONS - 1))
        return torch.cat(out)

    @torch.no_grad()
    def _values_sim(self, sim: Sim, games, players) -> torch.Tensor:
        out = []
        for lo in range(0, games.numel(), self.chunk):
            obs, mask = sim.encode(games[lo : lo + self.chunk], players[lo : lo + self.chunk])
            out.append(self.model(obs, mask)[1])
        return torch.cat(out)

    @torch.no_grad()
    def _returns_sim(self, views: list[PlayerView], cands: list[list[int]], true_hands=None) -> list[np.ndarray]:
        """Retours simulés (samples, top_k) pour chaque vue (même nombre de joueurs).

        Parties rangées par (vue, tirage, candidate) : partie b -> tirage global b // K.
        Une vue qui a moins de K candidates répète la dernière (colonnes ignorées ensuite).
        """
        V, n, K, S = len(views), views[0].n_players, max(len(c) for c in cands), self.samples
        dev = torch.device(self.device)
        gen = torch.Generator().manual_seed(self.rng.getrandbits(63))
        if self.belief > 0 and not self.oracle:
            hands = self._belief_hands(views, gen)
        else:
            hands = [self._sample_hands(v, gen, true_hands[i] if true_hands else None) for i, v in enumerate(views)]
        sims = [Sim.from_view(v, h, dev) for v, h in zip(views, hands)]
        sim = Sim.cat(sims).repeat_interleave(K)
        B = V * S * K
        ar = torch.arange(B, device=dev)
        sample_of = ar // K
        me = torch.tensor([v.player for v in views], device=dev).repeat_interleave(S * K)
        padded = torch.tensor([c + [c[-1]] * (K - len(c)) for c in cands], device=dev)  # (V, K)
        cand = padded[ar // (S * K), ar % K]
        players = torch.arange(n, device=dev)
        returns = torch.zeros(B, dtype=torch.float64, device=dev)
        totals = sim.total_penalties().clone()
        alive = torch.ones(B, dtype=torch.bool, device=dev)

        def rand(*shape):
            return torch.rand(*shape, generator=gen).to(dev)

        for step in range(self.horizon):
            idx = alive.nonzero().squeeze(1)
            if idx.numel() == 0:
                break
            m = idx.numel()
            u = rand(V * S, n)  # un tirage par (répartition, joueur), partagé par les candidates
            gs = idx.repeat_interleave(n)
            ps = players.repeat(m)
            if step == 0:  # le joueur lui-même joue la candidate : inutile de faire décider le réseau
                keep = ps != me[gs]
                gs, ps = gs[keep], ps[keep]
            cards = cand[idx, None].repeat(1, n)
            acts = self._sample_sim(sim, gs, ps, u[sample_of[gs], ps]) + 1
            pos = torch.searchsorted(idx, gs)
            cards[pos, ps] = acts

            def chooser(g, p, c):
                ur = rand(V * S)
                return self._sample_sim(sim, g, p, ur[sample_of[g]], pending=c) - ROW_ACTION

            sim.play(cards, idx, chooser)
            new = sim.total_penalties()
            deltas = (new - totals)[idx].double()
            totals = new.clone()
            mine = deltas.gather(1, me[idx, None]).squeeze(1)
            if self.reward == "relative":
                rel = mine - (deltas.sum(1) - mine) / (n - 1)
            else:
                rel = mine
            returns[idx] -= rel * self.reward_scale
            over = sim.game_over[idx]
            ended = idx[over | sim.round_over[idx]] if self.episode != "game" else idx[over]
            if self.win_bonus and bool(over.any()):
                go = idx[over]
                returns[go] += self.win_bonus * (sim.winners_share(me)[go].double() - 1 / n)
            alive[ended] = False
            if self.episode == "game":
                nr = idx[sim.round_over[idx]]
                if nr.numel():  # nouvelle distribution, la même pour toutes les candidates d'un tirage
                    sim.deal(nr, rand(V * S, C)[sample_of[nr]])

        idx = alive.nonzero().squeeze(1)
        if idx.numel():
            returns[idx] += self._values_sim(sim, idx, me[idx]).double()
        return list(returns.view(V, S, K).cpu().numpy())

    # --- Simulation de référence (une partie engine.Game par simulation) ------------------

    def _returns_ref(self, view: PlayerView, candidates: list[int]) -> np.ndarray:
        me = view.player
        n_cand = len(candidates)

        # sims[i] : (partie, index de la candidate) ; les candidates partagent les répartitions.
        games: list[Game] = []
        for s in range(self.samples):
            base = self._determinize(view, seed=self.rng.getrandbits(32))
            for _ in candidates:
                games.append(base.clone())
        returns = np.zeros(len(games))
        totals = [g.total_penalties() for g in games]
        alive = [True] * len(games)

        n = view.n_players
        for step in range(self.horizon):
            idx = [i for i, a in enumerate(alive) if a]
            if not idx:
                break
            # Nombres aléatoires communs : un tirage par (répartition, joueur), partagé par les candidates.
            u = np.array([[self.rng.random() for _ in range(n)] for _ in range(self.samples)])
            requests = [(i, p) for i in idx for p in range(n) if not (step == 0 and p == me)]
            actions = self._sample_actions(
                [games[i].view(p) for i, p in requests], [u[i // n_cand, p] for i, p in requests]
            )
            choices: dict[int, dict[int, int]] = {i: {} for i in idx}
            for (i, p), a in zip(requests, actions):
                choices[i][p] = a
            if step == 0:
                for i in idx:
                    choices[i][me] = candidates[i % n_cand]
            for i in idx:
                games[i].submit_cards(choices[i])
            # Choix de rangée éventuels (plusieurs possibles dans un même tour).
            while True:
                pending = [i for i in idx if games[i].phase == Phase.CHOOSE_ROW]
                if not pending:
                    break
                ur = [self.rng.random() for _ in range(self.samples)]
                rows = self._sample_actions(
                    [games[i].view(games[i].pending_choice[0]) for i in pending], [ur[i // n_cand] for i in pending]
                )
                for i, r in zip(pending, rows):
                    games[i].choose_row(games[i].pending_choice[0], r)
            for i in idx:
                g = games[i]
                new = g.total_penalties()
                deltas = [a - b for a, b in zip(new, totals[i])]
                totals[i] = new
                returns[i] += self._reward(deltas, me)
                if g.phase == Phase.GAME_OVER or (g.phase == Phase.ROUND_OVER and self.episode != "game"):
                    if g.phase == Phase.GAME_OVER and self.win_bonus:
                        winners = g.winners()
                        win = 1 / len(winners) if me in winners else 0.0
                        returns[i] += self.win_bonus * (win - 1 / g.n_players)
                    alive[i] = False
                elif g.phase == Phase.ROUND_OVER:
                    g.next_round()  # nouvelle distribution aléatoire, la valeur estimera la suite
                    totals[i] = g.total_penalties()

        # Valeur du réseau pour la suite.
        idx = [i for i, a in enumerate(alive) if a]
        if idx:
            _, values, _ = self._forward([games[i].view(me) for i in idx])
            for i, v in zip(idx, values):
                returns[i] += float(v)

        return returns

    def _summarize(self, per_cand: np.ndarray, candidates: list[int], prior: dict[int, float]) -> list[CardAnalysis]:
        root = np.sqrt(self.samples)

        def err(x: np.ndarray) -> float:
            return float(x.std(ddof=1) / root) if len(x) > 1 else float("nan")

        out = []
        for c, card in enumerate(candidates):
            col = per_cand[:, c]
            diff = col - per_cand[:, 0]  # la candidate 0 est le premier choix du réseau
            out.append(
                CardAnalysis(
                    card=card,
                    prior=prior[card],
                    value=float(col.mean()),
                    heads=float(col.mean()) / self.reward_scale,
                    std_err=err(col),
                    gain=float(diff.mean()),
                    gain_err=err(diff),
                )
            )
        out.sort(key=lambda a: a.value, reverse=True)
        return out

    # --- Interface Agent ----------------------------------------------------------------

    def choose_card(self, view: PlayerView) -> int:
        if len(view.hand) == 1:
            return view.hand[0]
        return self.pick(self.analyze(view))

    def pick(self, analysis: list[CardAnalysis]) -> int:
        """Meilleure carte simulée, sauf si son avance sur le choix du réseau n'est pas nette."""
        best = analysis[0]
        if self.margin <= 0:
            return best.card
        network = max(analysis, key=lambda a: a.prior)
        if best is network or best.gain > self.margin * best.gain_err:
            return best.card
        return network.card

    def choose_row(self, view: PlayerView) -> int:
        prior = self.policy(view)
        return max(prior, key=prior.get)
