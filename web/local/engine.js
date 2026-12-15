// Moteur de jeu (règles du jeu de cartes à rangées), portage fidèle de engine/game.py.
// Sert au site statique : la partie tourne entièrement dans le navigateur.
// Les tests (tests/test_site_js.py) vérifient qu'il joue exactement comme le moteur Python.

export const MAX_CARD = 104;
export const HAND_SIZE = 10;
export const N_ROWS = 4;
export const ROW_LIMIT = 5;
export const MIN_PLAYERS = 2;
export const MAX_PLAYERS = 10;

export const PHASE = { CHOOSE_CARDS: "choose_cards", CHOOSE_ROW: "choose_row", ROUND_OVER: "round_over", GAME_OVER: "game_over" };

export function bullheads(card) {
  if (card === 55) return 7;
  if (card % 11 === 0) return 5;
  if (card % 10 === 0) return 3;
  if (card % 5 === 0) return 2;
  return 1;
}
export const BULLHEADS = [0, ...Array.from({ length: MAX_CARD }, (_, i) => bullheads(i + 1))];

export function deckCards(mode, nPlayers) {
  if (nPlayers < MIN_PLAYERS || nPlayers > MAX_PLAYERS) throw new Error(`Nombre de joueurs invalide : ${nPlayers}`);
  const top = mode === "reduced" ? HAND_SIZE * nPlayers + N_ROWS : MAX_CARD;
  return Array.from({ length: top }, (_, i) => i + 1);
}

// Générateur pseudo-aléatoire à état sérialisable (mulberry32).
export class Rng {
  constructor(seed) {
    this.state = (seed ?? Math.floor(Math.random() * 2 ** 32)) >>> 0;
  }
  next() {
    let t = (this.state = (this.state + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  int(n) {
    return Math.floor(this.next() * n);
  }
  shuffle(a) {
    for (let i = a.length - 1; i > 0; i--) {
      const j = this.int(i + 1);
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
}

const rowPenalty = (row) => row.reduce((s, c) => s + BULLHEADS[c], 0);
const sortNum = (a) => a.sort((x, y) => x - y);

export class Game {
  constructor(config, seed) {
    this.config = { n_players: 4, mode: "reduced", target_score: 66, max_rounds: null, ...config };
    deckCards(this.config.mode, this.config.n_players);
    this.rng = new Rng(seed);
    this.n = this.config.n_players;
    this.deck = deckCards(this.config.mode, this.n);
    this.scores = Array(this.n).fill(0);
    this.roundIndex = -1;
    this.events = [];
    this.hands = [];
    this.rows = [];
    this.seen = new Set();
    this.roundPenalties = [];
    this.history = [];
    this.turn = 0;
    this.phase = PHASE.CHOOSE_CARDS;
    this.queue = [];
    this.pending = null;
    this.startRound();
  }

  /** Partie en phase « choix des cartes » à partir d'un état donné (simulation, assistant). */
  static fromState(config, hands, rows, seen, scores, roundPenalties, turn, roundIndex = 0, seed, history = []) {
    const g = Object.create(Game.prototype);
    g.config = { n_players: 4, mode: "reduced", target_score: 66, max_rounds: null, ...config };
    g.rng = new Rng(seed);
    g.n = g.config.n_players;
    g.deck = deckCards(g.config.mode, g.n);
    g.scores = [...scores];
    g.roundIndex = roundIndex;
    g.events = [];
    g.hands = hands.map((h) => sortNum([...h]));
    g.rows = rows.map((r) => [...r]);
    g.seen = new Set(seen);
    g.roundPenalties = [...roundPenalties];
    g.history = history.map((h) => [h[0].map((r) => [...r]), [...h[1]]]);
    g.turn = turn;
    g.phase = PHASE.CHOOSE_CARDS;
    g.queue = [];
    g.pending = null;
    return g;
  }

  startRound() {
    const cards = this.rng.shuffle([...this.deck]);
    const n = this.n;
    this.hands = Array.from({ length: n }, (_, i) => sortNum(cards.slice(i * HAND_SIZE, (i + 1) * HAND_SIZE)));
    const start = n * HAND_SIZE;
    this.rows = cards.slice(start, start + N_ROWS).map((c) => [c]);
    this.seen = new Set(this.rows.map((r) => r[0]));
    this.roundPenalties = Array(n).fill(0);
    this.history = [];
    this.turn = 0;
    this.roundIndex += 1;
    this.queue = [];
    this.pending = null;
    this.phase = PHASE.CHOOSE_CARDS;
  }

  nextRound() {
    if (this.phase !== PHASE.ROUND_OVER) throw new Error(`Impossible de démarrer une manche en phase ${this.phase}`);
    this.startRound();
  }

  endRound() {
    for (let p = 0; p < this.n; p++) this.scores[p] += this.roundPenalties[p];
    this.events.push({ type: "round_ended", round_index: this.roundIndex, penalties: [...this.roundPenalties], scores: [...this.scores] });
    const limit = this.config.max_rounds != null && this.roundIndex + 1 >= this.config.max_rounds;
    this.phase = Math.max(...this.scores) >= this.config.target_score || limit ? PHASE.GAME_OVER : PHASE.ROUND_OVER;
  }

  targetRow(card) {
    let best = null;
    let bestLast = 0;
    this.rows.forEach((row, i) => {
      const last = row[row.length - 1];
      if (bestLast < last && last < card) {
        best = i;
        bestLast = last;
      }
    });
    return best;
  }

  /** choices : tableau (ou objet) joueur -> carte, une carte par joueur. */
  submitCards(choices) {
    if (this.phase !== PHASE.CHOOSE_CARDS) throw new Error(`Impossible de jouer des cartes en phase ${this.phase}`);
    const cards = Array.from({ length: this.n }, (_, p) => choices[p]);
    if (cards.some((c) => c === undefined)) throw new Error("Chaque joueur doit choisir exactement une carte");
    cards.forEach((c, p) => {
      if (!this.hands[p].includes(c)) throw new Error(`Le joueur ${p} n'a pas la carte ${c}`);
    });
    this.history.push([this.rows.map((r) => [...r]), [...cards]]);
    cards.forEach((c, p) => {
      this.hands[p].splice(this.hands[p].indexOf(c), 1);
      this.seen.add(c);
    });
    const revealed = {};
    cards.forEach((c, p) => (revealed[p] = c));
    this.events.push({ type: "revealed", turn: this.turn, cards: revealed });
    this.queue = cards.map((c, p) => [c, p]).sort((a, b) => a[0] - b[0]);
    this.resolve();
  }

  chooseRow(player, row) {
    if (this.phase !== PHASE.CHOOSE_ROW || !this.pending) throw new Error("Aucun choix de rangée en attente");
    if (player !== this.pending.player) throw new Error(`C'est au joueur ${this.pending.player} de choisir une rangée`);
    if (!(row >= 0 && row < N_ROWS)) throw new Error(`Rangée invalide : ${row}`);
    this.takeRow(player, this.pending.card, row, "lowest");
    this.queue.shift();
    this.pending = null;
    this.resolve();
  }

  get pendingChoice() {
    return this.pending ? [this.pending.player, this.pending.card] : null;
  }

  takeRow(player, card, row, reason) {
    const taken = [...this.rows[row]];
    const penalty = rowPenalty(taken);
    this.roundPenalties[player] += penalty;
    this.rows[row] = [card];
    this.events.push({ type: "taken", player, card, row, taken, penalty, reason });
  }

  resolve() {
    while (this.queue.length) {
      const [card, player] = this.queue[0];
      const row = this.targetRow(card);
      if (row === null) {
        this.pending = { player, card };
        this.phase = PHASE.CHOOSE_ROW;
        return;
      }
      if (this.rows[row].length >= ROW_LIMIT) this.takeRow(player, card, row, "sixth");
      else {
        this.rows[row].push(card);
        this.events.push({ type: "placed", player, card, row });
      }
      this.queue.shift();
    }
    this.turn += 1;
    if (this.turn >= HAND_SIZE) this.endRound();
    else this.phase = PHASE.CHOOSE_CARDS;
  }

  view(player) {
    const pending = this.pending && this.pending.player === player ? this.pending.card : null;
    return {
      player,
      n_players: this.n,
      mode: this.config.mode,
      deck: this.deck,
      hand: [...this.hands[player]],
      rows: this.rows.map((r) => [...r]),
      seen: new Set(this.seen),
      scores: [...this.scores],
      round_penalties: [...this.roundPenalties],
      turn: this.turn,
      round_index: this.roundIndex,
      phase: this.phase,
      pending_card: pending,
      target_score: this.config.target_score,
      history: this.history,
    };
  }

  totalPenalties() {
    if (this.phase === PHASE.ROUND_OVER || this.phase === PHASE.GAME_OVER) return [...this.scores];
    return this.scores.map((s, p) => s + this.roundPenalties[p]);
  }

  rowPenalty(row) {
    return rowPenalty(this.rows[row]);
  }

  winners() {
    const best = Math.min(...this.scores);
    return this.scores.flatMap((s, p) => (s === best ? [p] : []));
  }

  /** Copie indépendante pour les simulations (sans les événements passés). */
  clone() {
    const g = Object.create(Game.prototype);
    g.config = this.config;
    g.rng = new Rng(this.rng.state);
    g.n = this.n;
    g.deck = this.deck;
    g.scores = [...this.scores];
    g.roundIndex = this.roundIndex;
    g.events = [];
    g.hands = this.hands.map((h) => [...h]);
    g.rows = this.rows.map((r) => [...r]);
    g.seen = new Set(this.seen);
    g.roundPenalties = [...this.roundPenalties];
    g.history = this.history;
    g.turn = this.turn;
    g.phase = this.phase;
    g.queue = this.queue.map((q) => [...q]);
    g.pending = this.pending ? { ...this.pending } : null;
    return g;
  }

  toJSON() {
    return {
      config: this.config, rng: this.rng.state, scores: this.scores, roundIndex: this.roundIndex, events: this.events,
      hands: this.hands, rows: this.rows, seen: [...this.seen], roundPenalties: this.roundPenalties, history: this.history,
      turn: this.turn, phase: this.phase, queue: this.queue, pending: this.pending,
    };
  }

  static fromJSON(d) {
    const g = Object.create(Game.prototype);
    Object.assign(g, d);
    g.rng = new Rng(d.rng);
    g.n = d.config.n_players;
    g.deck = deckCards(d.config.mode, g.n);
    g.seen = new Set(d.seen);
    return g;
  }
}

/** Cartes inconnues d'une vue : mains adverses (+ cartes non distribuées en mode complet). */
export function unseenOf(view) {
  const hand = new Set(view.hand);
  return view.deck.filter((c) => !view.seen.has(c) && !hand.has(c));
}
