// Joueurs de référence (portage de agents/heuristic.py) : le Hasard, l'Écart, le Compteur.

import { BULLHEADS, ROW_LIMIT, Rng, unseenOf } from "./engine.js";

const rowPenalty = (row) => row.reduce((s, c) => s + BULLHEADS[c], 0);
const last = (row) => row[row.length - 1];

export function targetRow(rows, card) {
  let best = null;
  let bestLast = 0;
  rows.forEach((row, i) => {
    if (bestLast < last(row) && last(row) < card) {
      best = i;
      bestLast = last(row);
    }
  });
  return best;
}

/** Rangée la moins pénalisante ; à égalité, celle qui a le moins de cartes (puis la première). */
export function cheapestRow(view) {
  let best = 0;
  for (let i = 1; i < view.rows.length; i++) {
    const a = [rowPenalty(view.rows[i]), view.rows[i].length];
    const b = [rowPenalty(view.rows[best]), view.rows[best].length];
    if (a[0] < b[0] || (a[0] === b[0] && a[1] < b[1])) best = i;
  }
  return best;
}

// min sur des tuples, comme en Python (premier minimum en cas d'égalité complète)
function minTuple(items) {
  let best = items[0];
  for (const it of items.slice(1)) {
    for (let k = 0; k < it.length; k++) {
      if (it[k] < best[k]) {
        best = it;
        break;
      }
      if (it[k] > best[k]) break;
    }
  }
  return best;
}

/** Arrondi à 2 décimales comme round(x, 2) en Python (égalités exactes vers le pair). */
export function round2(x) {
  const v = x * 100;
  const f = Math.floor(v);
  if (v - f === 0.5) return (f % 2 === 0 ? f : f + 1) / 100;
  return Number(x.toFixed(2));
}

export class RandomAgent {
  constructor(seed) {
    this.name = "random";
    this.rng = new Rng(seed);
  }
  chooseCard(view) {
    return view.hand[this.rng.int(view.hand.length)];
  }
  chooseRow(view) {
    return this.rng.int(view.rows.length);
  }
}

export class SmallestGapAgent {
  constructor() {
    this.name = "smallest_gap";
  }
  chooseCard(view) {
    const safe = [];
    const costly = [];
    for (const card of view.hand) {
      const row = targetRow(view.rows, card);
      if (row === null) costly.push([Math.min(...view.rows.map(rowPenalty)), card]);
      else if (view.rows[row].length >= ROW_LIMIT) costly.push([rowPenalty(view.rows[row]), card]);
      else safe.push([card - last(view.rows[row]), card]);
    }
    return safe.length ? minTuple(safe)[1] : minTuple(costly)[1];
  }
  chooseRow(view) {
    return cheapestRow(view);
  }
}

function comb(n, k) {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

export class CountingAgent {
  constructor() {
    this.name = "counting";
  }
  cardCosts(view) {
    const unseen = unseenOf(view);
    const nUnseen = Math.max(unseen.length, 1);
    const opponents = view.n_players - 1;
    const cheapest = Math.min(...view.rows.map(rowPenalty));
    const costs = new Map();
    for (const card of view.hand) {
      const rowIdx = targetRow(view.rows, card);
      if (rowIdx === null) {
        costs.set(card, cheapest);
        continue;
      }
      const row = view.rows[rowIdx];
      const between = unseen.filter((c) => last(row) < c && c < card);
      const p = between.length / nUnseen;
      const avgBh = between.length ? between.reduce((s, c) => s + BULLHEADS[c], 0) / between.length : 1.0;
      let cost = 0;
      for (let x = 0; x <= opponents; x++) {
        const prob = comb(opponents, x) * p ** x * (1 - p) ** (opponents - x);
        if (prob === 0) continue;
        let length = row.length;
        let penalty = rowPenalty(row);
        for (let i = 0; i < x; i++) {
          if (length >= ROW_LIMIT) [length, penalty] = [1, avgBh];
          else [length, penalty] = [length + 1, penalty + avgBh];
        }
        if (length >= ROW_LIMIT) cost += prob * penalty;
      }
      costs.set(card, cost);
    }
    return costs;
  }
  chooseCard(view) {
    const costs = this.cardCosts(view);
    const gap = (card) => {
      const row = targetRow(view.rows, card);
      return row !== null ? card - last(view.rows[row]) : 1000;
    };
    return minTuple([...costs.keys()].map((c) => [round2(costs.get(c)), gap(c), c]))[2];
  }
  chooseRow(view) {
    return cheapestRow(view);
  }
}
