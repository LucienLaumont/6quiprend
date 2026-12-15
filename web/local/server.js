// Le serveur de parties, dans le navigateur (portage de server/app.py et server/assistant.py) :
// mêmes routes, mêmes réponses JSON. Les décisions des bots tournent dans des threads de calcul.

import { BULLHEADS, deckCards, Game, HAND_SIZE, MAX_PLAYERS, MIN_PLAYERS, N_ROWS, PHASE, unseenOf } from "./engine.js";
import { Pool } from "./pool.js";
import { pickCard, summarize } from "./search.js";
import { gameStats, roundRecord, roundStats } from "./stats.js";

const HUMAN = 0;
const SEARCH_PARAMS = "samples=32&top_k=5&horizon=3";
const MODELS = ["victoire-v3", "cards-v2"];
const BASIC = ["random", "smallest_gap", "counting"];
export const AGENTS = [
  ...MODELS.map((m) => `search:checkpoints/${m}/best.pt?${SEARCH_PARAMS}`),
  ...MODELS.map((m) => `rl:checkpoints/${m}/best.pt`),
  ...BASIC,
];

export class HttpError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

let pool = null;
const getPool = () => (pool ??= new Pool(Math.max(1, Math.min((navigator.hardwareConcurrency || 2) - 1, 4))));

function checkAgent(spec) {
  if (BASIC.includes(spec)) return;
  const m = /^(rl|search):checkpoints\/([\w.-]+)\/best\.pt(\?.*)?$/.exec(spec);
  if (!m || !MODELS.includes(m[2])) throw new HttpError(400, `Joueur inconnu : ${spec}`);
}

const newId = () => crypto.randomUUID().replace(/-/g, "").slice(0, 12);
const round = (x, d) => Math.round(x * 10 ** d) / 10 ** d;

/** Analyse du Stratège répartie sur tous les threads : chacun simule une part des tirages. */
async function analyze(spec, view) {
  const p = getPool();
  const { prior, candidates, samples, rewardScale, margin, reward } = await p.call(spec, "candidates", view, null, 0);
  const priorMap = new Map(prior);
  const parts = Array.from({ length: p.size }, (_, i) => Math.floor(samples / p.size) + (i < samples % p.size ? 1 : 0)).filter(Boolean);
  const chunks = await Promise.all(parts.map((s, i) => p.call(spec, "returns", view, { candidates, samples: s }, i)));
  const returns = new Float64Array(chunks.reduce((n, c) => n + c.length, 0));
  let at = 0;
  for (const c of chunks) {
    returns.set(c, at);
    at += c.length;
  }
  const analysis = summarize(priorMap, candidates, returns, rewardScale);
  return { analysis, best: pickCard(analysis, margin), rewardScale, reward };
}

const chooseCard = (spec, view) => (view.hand.length === 1 ? Promise.resolve(view.hand[0]) : getPool().call(spec, "chooseCard", view));
const chooseRow = (spec, view) => getPool().call(spec, "chooseRow", view);

/** Une opération à la fois par session (comme le verrou du serveur Python). */
function serial(session, fn) {
  const run = session.queue.then(fn, fn);
  session.queue = run.catch(() => {});
  return run;
}

// --- Parties contre les bots --------------------------------------------------------------------

const PLAY_KEY = "tirage:parties";
const KEEP = 3; // parties gardées dans le navigateur (reprise après rechargement)

class Session {
  constructor(id, config, bots, advisor) {
    this.id = id;
    this.queue = Promise.resolve();
    if (!config) return;
    this.game = new Game(config, (Math.random() * 2 ** 32) >>> 0);
    this.bots = ["", ...bots];
    this.advisor = advisor;
    this.cursor = 0;
    this.archive = [];
    this.roundStart = 0;
    this.scoresBefore = Array(config.n_players).fill(0);
    this.history = [];
    this.hint = null;
  }

  toJSON() {
    const { id, bots, advisor, cursor, archive, roundStart, scoresBefore, history, hint } = this;
    return { id, game: this.game.toJSON(), bots, advisor, cursor, archive, roundStart, scoresBefore, history, hint };
  }

  static fromJSON(d) {
    const s = new Session(d.id);
    Object.assign(s, d);
    s.queue = Promise.resolve();
    s.game = Game.fromJSON(d.game);
    return s;
  }

  async resolveAiRowChoices() {
    const g = this.game;
    while (g.phase === PHASE.CHOOSE_ROW && g.pending.player !== HUMAN) {
      const p = g.pending.player;
      g.chooseRow(p, await chooseRow(this.bots[p], g.view(p)));
    }
  }

  noteAdvice(card) {
    const g = this.game;
    const h = this.hint;
    if (!h || h.round !== g.roundIndex || h.turn !== g.turn) return;
    const values = h.values;
    const best = String(h.best);
    let gap = null;
    if (card !== h.best && String(card) in values && best in values) {
      if (h.kind === "search") gap = round(values[String(card)] - values[best], 2);
      else if (h.kind === "expected_penalty") gap = round(values[best] - values[String(card)], 2);
    }
    this.history.push({ turn: g.turn + 1, advised: h.best, gap });
  }

  keepHint(hint, roundIndex, turn) {
    if (hint.decision === "card") this.hint = { ...hint, round: roundIndex, turn };
    return hint;
  }

  record() {
    const g = this.game;
    const done = g.phase === PHASE.ROUND_OVER || g.phase === PHASE.GAME_OVER;
    return roundRecord(g, g.events.slice(this.roundStart), this.history, this.scoresBefore, 0, done);
  }

  nextRound() {
    this.archive.push(this.record());
    this.game.nextRound();
    this.roundStart = this.game.events.length;
    this.scoresBefore = [...this.game.scores];
    this.history = [];
  }
}

const sessions = new Map();

function loadStore() {
  try {
    return JSON.parse(localStorage.getItem(PLAY_KEY)) || [];
  } catch {
    return [];
  }
}

function save(s) {
  const kept = loadStore().filter((d) => d.id !== s.id);
  kept.unshift(s.toJSON());
  while (kept.length) {
    try {
      localStorage.setItem(PLAY_KEY, JSON.stringify(kept.slice(0, KEEP)));
      return;
    } catch {
      kept.pop(); // stockage plein : on oublie les plus anciennes
    }
  }
}

function session(id) {
  if (!sessions.has(id)) {
    const d = loadStore().find((x) => x.id === id);
    if (!d) throw new HttpError(404, "Partie introuvable");
    sessions.set(id, Session.fromJSON(d));
  }
  return sessions.get(id);
}

function stateJson(s) {
  const g = s.game;
  const view = g.view(HUMAN);
  const events = g.events.slice(s.cursor);
  s.cursor = g.events.length;
  return {
    id: s.id,
    phase: g.phase,
    n_players: g.n,
    mode: g.config.mode,
    target_score: g.config.target_score,
    round: g.roundIndex + 1,
    turn: g.turn,
    rows: g.rows.map((r) => [...r]),
    hand: view.hand,
    scores: [...g.scores],
    round_penalties: [...g.roundPenalties],
    pending: g.pending ? { ...g.pending } : null,
    players: ["Toi", ...Array.from({ length: g.n - 1 }, (_, i) => `IA ${i + 1}`)],
    bots: s.bots,
    opponent: s.bots[1] ?? "",
    advisor: s.advisor,
    winners: g.phase === PHASE.GAME_OVER ? g.winners() : [],
    events: JSON.parse(JSON.stringify(events)),
  };
}

function gameConfig(req) {
  const n = req.n_players ?? 4;
  const target = req.target_score ?? 66;
  const mode = req.mode ?? "reduced";
  if (!Number.isInteger(n) || n < MIN_PLAYERS || n > MAX_PLAYERS) throw new HttpError(422, "Saisie invalide");
  if (!Number.isInteger(target) || target < 1) throw new HttpError(422, "Saisie invalide");
  if (mode !== "reduced" && mode !== "full") throw new HttpError(422, "Saisie invalide");
  try {
    deckCards(mode, n);
  } catch (e) {
    throw new HttpError(400, e.message);
  }
  return { n_players: n, mode, target_score: target };
}

async function newGame(req) {
  const config = gameConfig(req);
  const advisor = req.advisor ?? "counting";
  const bots = req.opponents ?? Array(config.n_players - 1).fill(req.opponent ?? "counting");
  if (bots.length !== config.n_players - 1) throw new HttpError(400, `Il faut un bot par siège adverse (${config.n_players - 1})`);
  for (const spec of new Set([...bots, advisor])) checkAgent(spec);
  const s = new Session(newId(), config, bots, advisor);
  sessions.set(s.id, s);
  const out = stateJson(s);
  save(s);
  return out;
}

async function play(s, { card }) {
  const g = s.game;
  if (g.phase !== PHASE.CHOOSE_CARDS) throw new HttpError(409, "Ce n'est pas le moment de jouer une carte");
  if (!g.hands[HUMAN].includes(card)) throw new HttpError(400, `Tu n'as pas la carte ${card}`);
  s.noteAdvice(card);
  const ai = await Promise.all(Array.from({ length: g.n - 1 }, (_, i) => chooseCard(s.bots[i + 1], g.view(i + 1))));
  g.submitCards([card, ...ai]);
  await s.resolveAiRowChoices();
  return stateJson(s);
}

async function playRow(s, { row }) {
  if (!Number.isInteger(row) || row < 0 || row > 3) throw new HttpError(422, "Saisie invalide");
  if (!s.game.pending || s.game.pending.player !== HUMAN) throw new HttpError(409, "Aucun choix de rangée attendu");
  s.game.chooseRow(HUMAN, row);
  await s.resolveAiRowChoices();
  return stateJson(s);
}

function nextRound(s) {
  if (s.game.phase !== PHASE.ROUND_OVER) throw new HttpError(409, "La manche n'est pas terminée");
  s.nextRound();
  return stateJson(s);
}

const valuesOf = (entries, digits) => Object.fromEntries(entries.map(([k, v]) => [String(k), round(v, digits)]));

async function hint(s) {
  const g = s.game;
  const view = g.view(HUMAN);
  const [roundIndex, turn] = [g.roundIndex, g.turn];
  if (!(view.phase === PHASE.CHOOSE_CARDS || (view.phase === PHASE.CHOOSE_ROW && view.pending_card !== null))) {
    throw new HttpError(409, "Pas de décision à prendre");
  }
  const spec = s.advisor;
  const isRow = view.pending_card !== null;
  const keep = (h) => s.keepHint({ decision: isRow ? "row" : "card", advisor: spec, ...h }, roundIndex, turn);
  if (spec.startsWith("search:") && !isRow) {
    const { analysis, best } = await analyze(spec, view);
    return keep({ kind: "search", best, values: Object.fromEntries(analysis.map((a) => [String(a.card), round(a.heads, 2)])) });
  }
  if (spec.startsWith("rl:")) {
    const entries = await getPool().call(spec, "actionProbs", view);
    const best = entries.reduce((a, b) => (b[1] > a[1] ? b : a))[0];
    return keep({ kind: "probability", best, values: valuesOf(entries, 4) });
  }
  if (spec === "counting" && !isRow) {
    const [entries, best] = await Promise.all([getPool().call(spec, "cardCosts", view), chooseCard(spec, view)]);
    return keep({ kind: "expected_penalty", best, values: valuesOf(entries, 4) });
  }
  const best = isRow ? await chooseRow(spec, view) : await chooseCard(spec, view);
  return keep({ kind: "choice", best, values: { [String(best)]: 1.0 } });
}

function gameStatsRoute(s) {
  const g = s.game;
  const records = [...s.archive, s.record()];
  return {
    n_players: g.n,
    target_score: g.config.target_score,
    phase: g.phase,
    rounds: records.map((r) => roundStats(r, g.n)),
    game: gameStats(records, g.n, g.totalPenalties()),
  };
}

// --- Assistant (partie réelle saisie au fil du jeu) ----------------------------------------------

const ME = 0;
const assists = new Map();

class AssistSession {
  constructor(id, config, advisor) {
    this.id = id;
    this.queue = Promise.resolve();
    this.config = config;
    this.advisor = advisor;
    this.game = null;
    this.history = [];
    this.archive = [];
    this.scoresBefore = [];
    this.firstTurn = 0;
  }

  record() {
    const g = this.game;
    if (!g) return null;
    const done = g.phase === PHASE.ROUND_OVER || g.phase === PHASE.GAME_OVER;
    return roundRecord(g, g.events, this.history, this.scoresBefore, this.firstTurn, done);
  }

  records() {
    const cur = this.record();
    return [...this.archive, ...(cur ? [cur] : [])];
  }

  startRound(hand, rows, played, scores, roundIndex, turn) {
    const n = this.config.n_players;
    const g = this.game;
    if (g && roundIndex > g.roundIndex) this.archive.push(this.record());
    this.scoresBefore = [...scores];
    this.firstTurn = turn;
    const hands = [[...hand].sort((a, b) => a - b), ...Array.from({ length: n - 1 }, () => [])];
    this.game = Game.fromState(this.config, hands, rows.map((c) => [c]), new Set([...rows, ...played]), scores, Array(n).fill(0), turn, roundIndex, 0);
    this.history = [];
  }
}

function assist(id) {
  if (!assists.has(id)) throw new HttpError(404, "Session introuvable");
  return assists.get(id);
}

function validateRound(config, hand, rows, played, turn) {
  const deck = new Set(deckCards(config.mode, config.n_players));
  const cards = [...hand, ...rows, ...played];
  if (rows.length !== N_ROWS) throw new HttpError(400, `Il faut exactement ${N_ROWS} cartes sur le plateau`);
  if (hand.length !== HAND_SIZE - turn) throw new HttpError(400, `Il faut ${HAND_SIZE - turn} cartes en main au tour ${turn + 1}`);
  if (new Set(cards).size !== cards.length) throw new HttpError(400, "Une même carte est saisie deux fois");
  const outside = [...new Set(cards)].filter((c) => !deck.has(c)).sort((a, b) => a - b);
  if (outside.length) throw new HttpError(400, `Cartes hors du paquet de ce mode : [${outside.join(", ")}]`);
}

function assistState(s) {
  const g = s.game;
  return {
    id: s.id,
    n_players: s.config.n_players,
    mode: s.config.mode,
    target_score: s.config.target_score,
    advisor: s.advisor,
    phase: g ? g.phase : "setup",
    round: g ? g.roundIndex + 1 : 0,
    turn: g ? g.turn : 0,
    hand: g ? [...g.hands[ME]] : [],
    rows: g ? g.rows.map((r) => [...r]) : [],
    scores: g ? [...g.scores] : [],
    round_penalties: g ? [...g.roundPenalties] : [],
    pending: g?.pending ? { ...g.pending } : null,
    unseen: g ? unseenOf(g.view(ME)).length : 0,
    seen: g ? [...g.seen].sort((a, b) => a - b) : [],
    history: JSON.parse(JSON.stringify(s.history)),
    taken: g ? g.events.filter((e) => e.type === "taken").map(({ player, row, card, penalty, reason }) => ({ player, row, card, penalty, reason })) : [],
  };
}

function newAssist(req) {
  const config = gameConfig(req);
  if (typeof req.advisor !== "string") throw new HttpError(422, "Saisie invalide");
  checkAgent(req.advisor);
  const s = new AssistSession(newId(), config, req.advisor);
  assists.set(s.id, s);
  return assistState(s);
}

const isIntList = (x) => Array.isArray(x) && x.every(Number.isInteger);

function assistRound(s, req) {
  const { hand, rows, played = [], turn = 0, scores = null } = req;
  if (!isIntList(hand) || !isIntList(rows) || !isIntList(played) || !Number.isInteger(turn) || turn < 0 || turn >= HAND_SIZE) {
    throw new HttpError(422, "Saisie invalide");
  }
  validateRound(s.config, hand, rows, played, turn);
  const n = s.config.n_players;
  const g = s.game;
  let sc;
  if (scores !== null) {
    if (!isIntList(scores)) throw new HttpError(422, "Saisie invalide");
    if (scores.length !== n) throw new HttpError(400, `Il faut ${n} scores`);
    sc = scores;
  } else sc = g ? [...g.scores] : Array(n).fill(0);
  const over = g && (g.phase === PHASE.ROUND_OVER || g.phase === PHASE.GAME_OVER);
  const roundIndex = over ? g.roundIndex + 1 : g ? g.roundIndex : 0;
  s.startRound(hand, rows, played, sc, roundIndex, turn);
  return assistState(s);
}

async function suggest(s) {
  const g = s.game;
  if (!g) throw new HttpError(409, "Saisis d'abord ta main et le plateau");
  const view = g.view(ME);
  const spec = s.advisor;
  if (g.phase === PHASE.CHOOSE_ROW && g.pending.player === ME) {
    const row = await chooseRow(spec, view);
    return { decision: "row", best: row, rows: g.rows.map((r) => r.reduce((t, c) => t + BULLHEADS[c], 0)) };
  }
  if (g.phase !== PHASE.CHOOSE_CARDS) throw new HttpError(409, "Pas de décision à prendre");
  if (spec.startsWith("search:")) {
    const { analysis, best, rewardScale, reward } = await analyze(spec, view);
    const k = rewardScale;
    return {
      decision: "card",
      kind: "search",
      best,
      cards: analysis.map((a) => ({
        card: a.card, prior: round(a.prior, 4), heads: round(a.heads, 2), std_err: round(a.std_err / k, 2),
        gain: round(a.gain / k, 2), gain_err: round(a.gain_err / k, 2),
      })),
      objective: reward,
    };
  }
  if (spec.startsWith("rl:")) {
    const entries = (await getPool().call(spec, "actionProbs", view)).sort((a, b) => b[1] - a[1]);
    return { decision: "card", kind: "policy", best: entries[0][0], cards: entries.map(([card, p]) => ({ card, prior: round(p, 4) })) };
  }
  return { decision: "card", kind: "choice", best: await chooseCard(spec, view), cards: [] };
}

function assistTurn(s, req) {
  const g = s.game;
  if (!g || g.phase !== PHASE.CHOOSE_CARDS) throw new HttpError(409, "Ce n'est pas le moment de saisir un tour");
  const n = s.config.n_players;
  const myCard = req.my_card;
  const others = Object.fromEntries(Object.entries(req.others || {}).map(([p, c]) => [Number(p), c]));
  if (!Number.isInteger(myCard) || !Object.values(others).every(Number.isInteger)) throw new HttpError(422, "Saisie invalide");
  const keys = Object.keys(others).map(Number).sort((a, b) => a - b);
  if (keys.length !== n - 1 || keys.some((p, i) => p !== i + 1)) throw new HttpError(400, `Il faut la carte de chacun des ${n - 1} adversaires`);
  if (!g.hands[ME].includes(myCard)) throw new HttpError(400, `Tu n'as pas la carte ${myCard}`);
  const visible = new Set([...g.seen, ...g.hands[ME]]);
  const cards = Object.values(others);
  if (new Set(cards).size !== cards.length || cards.some((c) => visible.has(c))) {
    throw new HttpError(400, "Une carte adverse est déjà connue (en main, sur le plateau ou déjà jouée)");
  }
  if (cards.some((c) => !g.deck.includes(c))) throw new HttpError(400, "Carte adverse hors du paquet de ce mode");
  for (const p of keys) g.hands[p] = [others[p]];
  const shown = { 0: myCard };
  for (const p of keys) shown[String(p)] = others[p];
  s.history.push({ turn: g.turn + 1, cards: shown, advised: req.advised ?? null, gap: req.gap ?? null });
  g.submitCards([myCard, ...keys.map((p) => others[p])]);
  return assistState(s);
}

function assistRow(s, { row }) {
  if (!Number.isInteger(row) || row < 0 || row > 3) throw new HttpError(422, "Saisie invalide");
  const g = s.game;
  if (!g || g.phase !== PHASE.CHOOSE_ROW) throw new HttpError(409, "Aucun choix de rangée en attente");
  g.chooseRow(g.pending.player, row);
  return assistState(s);
}

function assistStats(s) {
  const n = s.config.n_players;
  const records = s.records();
  const g = s.game;
  return {
    n_players: n,
    target_score: s.config.target_score,
    phase: g ? g.phase : "setup",
    rounds: records.map((r) => roundStats(r, n)),
    game: gameStats(records, n, g ? g.totalPenalties() : Array(n).fill(0)),
  };
}

// --- Routage ----------------------------------------------------------------------------------

/** Répond à une requête /api/... de partie ; null si la route n'est pas de ce module. */
export async function handle(method, path, body) {
  let m;
  if (path === "/api/agents" && method === "GET") return { agents: AGENTS };
  if (path === "/api/games" && method === "POST") return newGame(body);
  if ((m = /^\/api\/games\/(\w+)(?:\/([\w-]+))?$/.exec(path))) {
    const s = session(m[1]);
    const action = m[2] ?? "";
    const routes = {
      "GET ": () => stateJson(s),
      "POST play": () => play(s, body),
      "POST row": () => playRow(s, body),
      "POST next-round": () => nextRound(s),
      "GET hint": () => hint(s),
      "GET stats": () => gameStatsRoute(s),
    };
    const fn = routes[`${method} ${action}`];
    if (!fn) return null;
    return serial(s, async () => {
      const out = await fn();
      if (method === "POST" || action === "") save(s);
      return out;
    });
  }
  if (path === "/api/assist" && method === "POST") return newAssist(body);
  if ((m = /^\/api\/assist\/(\w+)(?:\/(\w+))?$/.exec(path))) {
    const s = assist(m[1]);
    const action = m[2] ?? "";
    const routes = {
      "GET ": () => assistState(s),
      "POST round": () => assistRound(s, body),
      "GET suggest": () => suggest(s),
      "POST turn": () => assistTurn(s, body),
      "POST row": () => assistRow(s, body),
      "GET stats": () => assistStats(s),
    };
    const fn = routes[`${method} ${action}`];
    return fn ? serial(s, fn) : null;
  }
  return null;
}
