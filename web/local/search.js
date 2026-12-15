// Joueurs à réseau pour le site statique : le Réseau seul (RLAgent) et le Stratège (SearchAgent),
// portage de rl/agent.py et rl/search.py (algorithme de référence, impl="ref").
//
// Le Stratège tire des mains adverses plausibles (information visible seulement), simule `horizon`
// tours pour les `top_k` cartes préférées du réseau sur `samples` tirages, avec des nombres aléatoires
// communs à toutes les candidates, puis garde la carte au meilleur retour moyen.

import { Game, PHASE, Rng, unseenOf } from "./engine.js";

export class RLAgent {
  constructor(net) {
    this.net = net;
    this.name = `rl:${net.name}`;
  }
  actionProbs(view) {
    return this.net.policy(view).probs;
  }
  argmax(view) {
    let best = null;
    let bp = -1;
    for (const [k, p] of this.net.policy(view).probs) if (p > bp) [best, bp] = [k, p];
    return best;
  }
  chooseCard(view) {
    return this.argmax(view);
  }
  chooseRow(view) {
    return this.argmax(view);
  }
}

export class SearchAgent {
  constructor(net, { samples = 32, top_k = 5, horizon = 3, margin = 0, seed = 0 } = {}) {
    this.net = net;
    this.name = `search:${net.name}`;
    this.samples = samples;
    this.topK = top_k;
    this.horizon = horizon;
    this.margin = margin;
    this.rng = new Rng(seed);
    const meta = net.meta || {};
    this.episode = meta.episode || "round";
    this.reward = meta.reward || "absolute";
    this.winBonus = meta.win_bonus || 0;
    this.rewardScale = meta.reward_scale || 0.1;
  }

  policy(view) {
    return this.net.policy(view).probs;
  }

  /** Action tirée par inversion de la fonction de répartition (même u -> même choix). */
  sample(view, u) {
    const probs = this.net.policy(view).probs;
    let total = 0;
    for (const p of probs.values()) total += p;
    const x = u * total;
    let acc = 0;
    let lastKey = null;
    for (const [k, p] of probs) {
      acc += p;
      lastKey = k;
      if (acc > x) return k;
    }
    return lastKey;
  }

  determinize(view) {
    const pool = this.rng.shuffle(unseenOf(view).sort((a, b) => a - b));
    const h = view.hand.length;
    if (pool.length < h * (view.n_players - 1)) throw new Error(`État incohérent : ${pool.length} cartes inconnues`);
    const hands = [];
    let k = 0;
    for (let p = 0; p < view.n_players; p++) {
      if (p === view.player) hands.push([...view.hand]);
      else {
        hands.push(pool.slice(k, k + h));
        k += h;
      }
    }
    const config = { n_players: view.n_players, mode: view.mode, target_score: view.target_score };
    return Game.fromState(config, hands, view.rows, view.seen, view.scores, view.round_penalties, view.turn, view.round_index, Math.floor(this.rng.next() * 2 ** 32));
  }

  rewardOf(deltas, me) {
    if (this.reward === "relative") {
      const others = (deltas.reduce((s, x) => s + x, 0) - deltas[me]) / (deltas.length - 1);
      return -(deltas[me] - others) * this.rewardScale;
    }
    return -deltas[me] * this.rewardScale;
  }

  /** Cartes candidates : les top_k préférées du réseau (déterministe : même liste dans chaque thread). */
  candidates(view) {
    const prior = this.policy(view);
    return { prior, candidates: [...prior.keys()].sort((a, b) => prior.get(b) - prior.get(a)).slice(0, this.topK) };
  }

  analyze(view) {
    const { prior, candidates } = this.candidates(view);
    return this.summarize(prior, candidates, this.returns(view, candidates, this.samples));
  }

  /** Retours simulés, tableau [tirage][candidate] (aplati), pour `S` tirages. */
  returns(view, candidates, S) {
    const K = candidates.length;
    const me = view.player;
    const n = view.n_players;
    const games = [];
    for (let s = 0; s < S; s++) {
      const base = this.determinize(view);
      for (let k = 0; k < K; k++) games.push(base.clone());
    }
    const returns = new Float64Array(games.length);
    const totals = games.map((g) => g.totalPenalties());
    const alive = games.map(() => true);

    for (let step = 0; step < this.horizon; step++) {
      if (!alive.some(Boolean)) break;
      const u = Array.from({ length: S }, () => Array.from({ length: n }, () => this.rng.next()));
      // Au premier tour, les adversaires voient la même chose quelle que soit la candidate : un seul calcul par tirage.
      const firstOpp = step === 0 ? Array.from({ length: S }, (_, s) => {
        const g = games[s * K];
        return Array.from({ length: n }, (_, p) => (p === me ? null : this.sample(g.view(p), u[s][p])));
      }) : null;
      games.forEach((g, i) => {
        if (!alive[i]) return;
        const s = Math.floor(i / K);
        const choices = step === 0
          ? firstOpp[s].map((c, p) => (p === me ? candidates[i % K] : c))
          : Array.from({ length: n }, (_, p) => this.sample(g.view(p), u[s][p]));
        g.submitCards(choices);
      });
      // Choix de rangée éventuels (plusieurs possibles dans un même tour).
      for (;;) {
        const pending = games.map((g, i) => i).filter((i) => alive[i] && games[i].phase === PHASE.CHOOSE_ROW);
        if (!pending.length) break;
        const ur = Array.from({ length: S }, () => this.rng.next());
        for (const i of pending) {
          const g = games[i];
          g.chooseRow(g.pending.player, this.sample(g.view(g.pending.player), ur[Math.floor(i / K)]));
        }
      }
      games.forEach((g, i) => {
        if (!alive[i]) return;
        const now = g.totalPenalties();
        const deltas = now.map((x, p) => x - totals[i][p]);
        totals[i] = now;
        returns[i] += this.rewardOf(deltas, me);
        if (g.phase === PHASE.GAME_OVER || (g.phase === PHASE.ROUND_OVER && this.episode !== "game")) {
          if (g.phase === PHASE.GAME_OVER && this.winBonus) {
            const w = g.winners();
            returns[i] += this.winBonus * ((w.includes(me) ? 1 / w.length : 0) - 1 / g.n);
          }
          alive[i] = false;
        } else if (g.phase === PHASE.ROUND_OVER) {
          g.nextRound(); // nouvelle distribution ; la valeur estimera la suite
          totals[i] = g.totalPenalties();
        }
      });
    }
    games.forEach((g, i) => {
      if (alive[i]) returns[i] += this.net.forward(g.view(me), "value").value;
    });
    return returns;
  }

  summarize(prior, candidates, returns) {
    return summarize(prior, candidates, returns, this.rewardScale);
  }

  pick(analysis) {
    return pickCard(analysis, this.margin);
  }

  chooseCard(view) {
    if (view.hand.length === 1) return view.hand[0];
    return this.pick(this.analyze(view));
  }

  chooseRow(view) {
    const probs = this.policy(view);
    let best = null;
    let bp = -1;
    for (const [k, p] of probs) if (p > bp) [best, bp] = [k, p];
    return best;
  }
}

const stdErr = (xs) => {
  if (xs.length < 2) return NaN;
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  const v = xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1);
  return Math.sqrt(v / xs.length);
};

/** Statistiques par candidate à partir des retours [tirage][candidate] (éventuellement réunis
 *  depuis plusieurs threads) ; triées de la meilleure à la moins bonne. prior : Map carte -> p. */
export function summarize(prior, candidates, returns, rewardScale) {
  const K = candidates.length;
  const S = returns.length / K;
  const col = (k) => Array.from({ length: S }, (_, s) => returns[s * K + k]);
  const top = col(0);
  const out = candidates.map((card, k) => {
    const c = col(k);
    const diff = c.map((x, s) => x - top[s]);
    const value = c.reduce((a, b) => a + b, 0) / S;
    return {
      card, prior: prior.get(card), value, heads: value / rewardScale, std_err: stdErr(c),
      gain: diff.reduce((a, b) => a + b, 0) / S, gain_err: stdErr(diff),
    };
  });
  return out.sort((a, b) => b.value - a.value);
}

/** Meilleure carte simulée, sauf si son avance sur le choix du réseau n'est pas nette (margin). */
export function pickCard(analysis, margin) {
  const best = analysis[0];
  if (margin <= 0) return best.card;
  const network = analysis.reduce((a, b) => (b.prior > a.prior ? b : a));
  if (best === network || best.gain > margin * best.gain_err) return best.card;
  return network.card;
}
