// Réseau politique + valeur (portage de rl/model.py et rl/encoding.py) pour le site statique.
// Seules les cartes en main sont encodées et évaluées : c'est aussi ce que fait le modèle Python
// (il ignore les autres cartes), le résultat est donc le même pour bien moins de calcul.

import { BULLHEADS, HAND_SIZE, MAX_CARD, MAX_PLAYERS, MIN_PLAYERS, N_ROWS, ROW_LIMIT, unseenOf } from "./engine.js";

export const ROW_ACTION = MAX_CARD;
const SCORE_SCALE = 66;
const PENALTY_SCALE = 10;
const LEGACY = MAX_PLAYERS - MIN_PLAYERS + 1 + HAND_SIZE + 9;
export const GLOBAL_FEATURES = LEGACY + 5;
export const CARD_FEATURES = 19;
export const ROW_FEATURES = ROW_LIMIT + 4;

/** Rangées triées par dernière carte croissante : indices dans view.rows. */
export const rowOrder = (rows) => rows.map((_, i) => i).sort((a, b) => rows[a][rows[a].length - 1] - rows[b][rows[b].length - 1]);

/** Encodage d'une vue : global, caractéristiques des cartes en main, rangées triées. */
export function encode(view) {
  const order = rowOrder(view.rows);
  const rows = order.map((i) => view.rows[i]);
  const ends = rows.map((r) => r[r.length - 1]);
  const lengths = rows.map((r) => r.length);
  const pens = rows.map((r) => r.reduce((s, c) => s + BULLHEADS[c], 0));
  const minPen = Math.min(...pens);
  const unseen = unseenOf(view);
  const nUnseenRaw = unseen.length;
  const nUnseen = Math.max(nUnseenRaw, 1);
  const cum = new Int32Array(MAX_CARD + 2); // cum[x] = cartes inconnues <= x
  for (const c of unseen) cum[c] += 1;
  for (let x = 1; x <= MAX_CARD + 1; x++) cum[x] += cum[x - 1];
  const opponents = view.n_players - 1;

  const hand = [...view.hand].sort((a, b) => a - b);
  const cards = new Float32Array(hand.length * CARD_FEATURES);
  hand.forEach((c, i) => {
    const f = cards.subarray(i * CARD_FEATURES, (i + 1) * CARD_FEATURES);
    let k = -1;
    for (const e of ends) if (e < c) k += 1;
    const lowest = k < 0;
    const kk = lowest ? 0 : k;
    const last = lowest ? 0 : ends[kk];
    const between = lowest ? 0 : cum[c - 1] - cum[last];
    f[0] = 1;
    f[3] = c / MAX_CARD;
    f[4] = BULLHEADS[c] / 7;
    f[5] = lowest ? 1 : 0;
    if (!lowest) f[6 + lengths[kk] - 1] = 1;
    f[11] = lowest ? 0 : pens[kk] / PENALTY_SCALE;
    f[12] = lowest ? 0 : (c - last) / MAX_CARD;
    f[13] = between / nUnseen;
    f[14] = between / 10;
    f[15] = (opponents * between) / nUnseen;
    f[16] = cum[c - 1] / nUnseen;
    f[17] = (k + 1) / N_ROWS;
    f[18] = lowest ? minPen / PENALTY_SCALE : 0;
  });

  const rowF = new Float32Array(N_ROWS * ROW_FEATURES);
  for (let i = 0; i < N_ROWS; i++) {
    const f = rowF.subarray(i * ROW_FEATURES, (i + 1) * ROW_FEATURES);
    f[lengths[i] - 1] = 1;
    f[ROW_LIMIT] = pens[i] / PENALTY_SCALE;
    f[ROW_LIMIT + 1] = ends[i] / MAX_CARD;
    const next = i + 1 < N_ROWS ? ends[i + 1] : MAX_CARD + 1;
    f[ROW_LIMIT + 2] = (cum[next - 1] - cum[ends[i]]) / nUnseen;
    f[ROW_LIMIT + 3] = pens[i] === minPen ? 1 : 0;
  }

  const g = new Float32Array(GLOBAL_FEATURES);
  g[view.n_players - MIN_PLAYERS] = 1;
  const oTurn = MAX_PLAYERS - MIN_PLAYERS + 1;
  g[oTurn + Math.min(view.turn, HAND_SIZE - 1)] = 1;
  const o = oTurn + HAND_SIZE;
  const others = view.scores.filter((_, p) => p !== view.player);
  const mine = view.scores[view.player];
  const pending = view.pending_card;
  g[o] = view.mode === "full" ? 1 : 0;
  g[o + 1] = pending != null ? 1 : 0;
  g[o + 2] = mine / SCORE_SCALE;
  g[o + 3] = Math.max(...others) / SCORE_SCALE;
  g[o + 4] = Math.min(...others) / SCORE_SCALE;
  g[o + 5] = nUnseenRaw / MAX_CARD;
  g[o + 6] = view.hand.length / HAND_SIZE;
  if (pending != null) {
    g[o + 7] = pending / MAX_CARD;
    g[o + 8] = BULLHEADS[pending] / 7;
  }
  const target = Math.max(view.target_score, 1);
  const oppMean = others.reduce((s, x) => s + x, 0) / others.length;
  g[LEGACY] = oppMean / target;
  g[LEGACY + 1] = Math.max(target - Math.max(...view.scores), 0) / target;
  g[LEGACY + 2] = (mine - oppMean) / target;
  g[LEGACY + 3] = others.filter((s) => s < mine).length / others.length;
  g[LEGACY + 4] = Math.min(view.round_index, 10) / 10;
  return { glob: g, hand, cards, rows: rowF, order, pending: pending != null };
}

class Linear {
  constructor(w, b, shape) {
    [this.out, this.in] = shape;
    this.w = w;
    this.b = b;
  }
  /** out = b + W[:, from:from+len] · x  (+ base si fourni) */
  apply(x, from = 0, len = this.in, base = null) {
    const y = new Float32Array(this.out);
    const { w, in: n } = this;
    const end4 = len - (len % 4);
    for (let i = 0; i < this.out; i++) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      const row = i * n + from;
      let j = 0;
      for (; j < end4; j += 4) {
        s0 += w[row + j] * x[j];
        s1 += w[row + j + 1] * x[j + 1];
        s2 += w[row + j + 2] * x[j + 2];
        s3 += w[row + j + 3] * x[j + 3];
      }
      for (; j < len; j++) s0 += w[row + j] * x[j];
      y[i] = (base ? base[i] : this.b[i]) + (s0 + s1) + (s2 + s3);
    }
    return y;
  }
  applyMany(xs, from = 0, len = this.in, base = null) {
    return xs.map((x) => this.apply(x, from, len, base));
  }
}
const relu = (y) => {
  for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0;
  return y;
};
// W·[x ; y] en deux morceaux : la partie commune (y) se calcule une fois pour toutes les cartes.
const concat = (...xs) => {
  const out = new Float32Array(xs.reduce((s, x) => s + x.length, 0));
  let o = 0;
  for (const x of xs) {
    out.set(x, o);
    o += x.length;
  }
  return out;
};

export class Net {
  constructor(manifest, buffer) {
    this.name = manifest.name;
    this.meta = manifest.meta;
    this.h = manifest.hidden;
    const all = new Float32Array(buffer);
    const t = (k) => {
      const { shape, offset } = manifest.tensors[k];
      return all.subarray(offset, offset + shape.reduce((a, b) => a * b, 1));
    };
    const lin = (prefix) => new Linear(t(`${prefix}.weight`), t(`${prefix}.bias`), manifest.tensors[`${prefix}.weight`].shape);
    for (const m of ["global_net", "card_embed", "card_head", "row_embed", "row_head", "value_head"]) {
      this[m] = [lin(`${m}.0`), lin(`${m}.2`)];
    }
  }

  static async load(url) {
    const manifest = await (await fetch(`${url}.json`)).json();
    const buffer = await (await fetch(`${url}.bin`)).arrayBuffer();
    return new Net(manifest, buffer);
  }

  /** { cards: Map carte -> logit, rows: [logit] dans l'ordre trié, order, value } ; logits non masqués.
   *  need : "all", "policy" (cartes OU rangées selon la décision, sans la valeur) ou "value". */
  forward(view, need = "all") {
    const e = encode(view);
    const H = this.h;
    const g = relu(this.global_net[1].apply(relu(this.global_net[0].apply(e.glob))));
    const [ce0, ce1] = this.card_embed;
    const gPart = ce0.apply(g, CARD_FEATURES, H); // contribution de g, commune à toutes les cartes
    const feats = e.hand.map((_, i) => e.cards.subarray(i * CARD_FEATURES, (i + 1) * CARD_FEATURES));
    const hcs = ce1.applyMany(ce0.applyMany(feats, 0, CARD_FEATURES, gPart).map(relu)).map(relu);
    const handVec = new Float32Array(H);
    for (const hc of hcs) for (let j = 0; j < H; j++) handVec[j] += hc[j];
    if (hcs.length) for (let j = 0; j < H; j++) handVec[j] /= hcs.length;
    const ctx = concat(handVec, g);
    const out = { cards: new Map(), rows: [], order: e.order, pending: e.pending, value: NaN };
    const wantCards = need === "all" || (need === "policy" && !e.pending);
    const wantRows = need === "all" || (need === "policy" && e.pending);
    if (wantCards && hcs.length) {
      const [ch0, ch1] = this.card_head;
      const ctxCard = ch0.apply(ctx, H, 2 * H);
      const logits = ch1.applyMany(ch0.applyMany(hcs, 0, H, ctxCard).map(relu));
      e.hand.forEach((c, i) => out.cards.set(c, logits[i][0]));
    }
    if (wantRows) {
      const [re0, re1] = this.row_embed;
      const [rh0, rh1] = this.row_head;
      const gRow = re0.apply(g, ROW_FEATURES, H);
      const ctxRow = rh0.apply(ctx, H, 2 * H);
      const rf = Array.from({ length: N_ROWS }, (_, i) => e.rows.subarray(i * ROW_FEATURES, (i + 1) * ROW_FEATURES));
      const hr = re1.applyMany(re0.applyMany(rf, 0, ROW_FEATURES, gRow).map(relu)).map(relu);
      out.rows = rh1.applyMany(rh0.applyMany(hr, 0, H, ctxRow).map(relu)).map((y) => y[0]);
    }
    if (need === "all" || need === "value") out.value = this.value_head[1].apply(relu(this.value_head[0].apply(ctx)))[0];
    return out;
  }

  /** Probabilités des options légales : cartes (numéro -> p) ou rangées (indice moteur -> p). */
  policy(view, withValue = false) {
    const out = this.forward(view, withValue ? "all" : "policy");
    const entries = out.pending ? out.rows.map((l, i) => [out.order[i], l]) : [...out.cards.entries()];
    const m = Math.max(...entries.map((x) => x[1]));
    const ex = entries.map(([k, l]) => [k, Math.exp(l - m)]);
    const z = ex.reduce((s, x) => s + x[1], 0);
    return { probs: new Map(ex.map(([k, v]) => [k, v / z])), value: out.value };
  }
}
