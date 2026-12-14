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
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from engine import Game, GameConfig, Phase, PlayerView

from .encoding import decode, encode_batch
from .model import PolicyValueNet, load_checkpoint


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
    ) -> None:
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
        prior = self.policy(view)
        candidates = sorted(prior, key=prior.get, reverse=True)[: self.top_k]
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

        per_cand = returns.reshape(self.samples, n_cand)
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
