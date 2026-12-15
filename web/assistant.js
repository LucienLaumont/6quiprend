// Tirage · assistant de table : suivi d'une vraie partie autour d'une table et conseils du conseiller.
// Le serveur (server/assistant.py) tient l'état ; cette page saisit ce que voit le joueur,
// anime la pose des cartes, garde un journal des saisies (pour corriger par rejeu) et affiche le bilan.

import { parseCards, rowPenalty } from "/static/cards.js";
import { HEAD_PATH, cardBack, tcard } from "/static/tirage.js";
import { renderStats } from "/static/assistant-stats.js";

/** Carte Tirage dont la taille suit --card-w (fixée par le plateau, la main, le bandeau…). */
function cardEl(c) {
  const d = tcard(c);
  d.style.removeProperty("--s");
  d.classList.add("card");
  return d;
}
function cardBackEl() {
  const d = cardBack();
  d.classList.add("card", "back");
  return d;
}
function slotEl(sixth) {
  const d = document.createElement("div");
  d.className = `card slot${sixth ? " sixth" : ""}`;
  if (sixth) d.textContent = "6ᵉ";
  return d;
}
const HEAD = `<svg class="hd" viewBox="0 0 24 24" aria-hidden="true"><path d="${HEAD_PATH}"/></svg>`;

// Le site est zoomé en CSS (--zoom, tirage.css) : les mesures du navigateur (getBoundingClientRect, clientX,
// innerWidth) sont en pixels d'écran, les positions qu'on écrit en pixels CSS. On divise donc par le zoom.
const zoom = () => parseFloat(getComputedStyle(document.documentElement).zoom) || 1;
const box = (el) => {
  const r = el.getBoundingClientRect();
  const z = zoom();
  return { left: r.left / z, top: r.top / z, right: r.right / z, bottom: r.bottom / z, width: r.width / z, height: r.height / z };
};
const viewW = () => innerWidth / zoom();
const viewH = () => innerHeight / zoom();
const $ = (id) => document.getElementById(id);
const HAND = 10;
const N_ROWS = 4;
const ROW_LIMIT = 5;
// Couleurs des adversaires : ordre fixe, validé (daltonisme, contraste) sur le fond Tirage ; toi, tu restes à l'encre.
const COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263", "#9a93ad"];
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const wait = (ms) => new Promise((r) => setTimeout(r, motion.matches ? 0 : ms));
const fmt = (x, d = 1) => x.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
const signed = (x, d = 1) => `${x > 0 ? "+" : x < 0 ? "−" : "±"}${fmt(Math.abs(x), d)}`;
const pct = (p) => `${Math.round(p * 100)} %`;
const esc = (s) => String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const penOf = (c) => (c === 55 ? 7 : c % 11 === 0 ? 5 : c % 10 === 0 ? 3 : c % 5 === 0 ? 2 : 1);

const store = {
  get(k, d = null) {
    try {
      const v = localStorage.getItem(k);
      return v === null ? d : JSON.parse(v);
    } catch {
      return d;
    }
  },
  set(k, v) {
    try {
      localStorage.setItem(k, JSON.stringify(v));
    } catch {}
  },
  del(k) {
    try {
      localStorage.removeItem(k);
    } catch {}
  },
};

// --- État ---------------------------------------------------------------------------
let S = null; // état renvoyé par le serveur
let meta = { names: [], log: [], config: null }; // propre à la page : noms et journal des saisies
let suggestion = null;
let sugKeyLoaded = null;
let sugPromiseKey = null;
let selected = null; // carte que je pose ce tour
let anim = null; // pose en cours : { rows, queue, base, rp, nodes, waiting }
let busy = false;
let oppKey = null;
let oppPrefill = null;
let handKey = null;
let deal = { hand: [], rows: [], active: "hand" };

const isOver = () => S && (S.phase === "round_over" || S.phase === "game_over");
const nameOf = (p) => meta.names?.[p]?.trim() || (p === 0 ? "Toi" : `Joueur ${p + 1}`);
const colorOf = (p) => (p === 0 ? "var(--ink)" : COLORS[Math.min(p - 1, COLORS.length - 1)]);
const avatar = (p, name = nameOf(p)) =>
  `<span class="avatar${p === 0 ? " me" : ""}" style="--c:${colorOf(p)}">${esc((name.trim()[0] || "?").toUpperCase())}</span>`;
const deckSize = () => (S.mode === "reduced" ? 10 * S.n_players + 4 : 104);
const saveMeta = () => S && store.set(`souffleur:${S.id}`, meta);

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(typeof data.detail === "string" ? data.detail : res.status === 422 ? "Saisie invalide" : `Erreur ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

function toast(msg, ms = 2600) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  t.style.animation = "none";
  void t.offsetWidth;
  t.style.animation = "";
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), ms);
}

// --- Navigation -------------------------------------------------------------------------
const SCREENS = ["setup", "deal", "play", "stats"];
function show(screen) {
  for (const s of SCREENS) $(`screen-${s}`).hidden = s !== screen;
  const order = SCREENS;
  document.querySelectorAll("#steps li").forEach((li) => {
    const i = order.indexOf(li.dataset.step);
    li.classList.toggle("current", li.dataset.step === screen);
    li.classList.toggle("done", i < order.indexOf(screen));
  });
  document.body.classList.toggle("is-play", screen === "play");
  document.body.classList.toggle("is-form", screen === "setup" || screen === "deal");
  window.scrollTo({ top: 0, behavior: motion.matches ? "auto" : "smooth" });
  if (screen === "play") layout();
}

// --- Mise en page du jeu : tout tient dans la fenêtre ------------------------------------
const narrow = () => viewW() <= 860;

/** Taille des cartes selon la place : main dans le bandeau, plateau dans l'espace restant. */
function layout() {
  if ($("screen-play").hidden) return;
  const dock = $("dock");
  const handW = narrow()
    ? Math.floor(clamp((dock.clientWidth - 20 - 9 * 4) / 10, 30, 56))
    : Math.floor(clamp(Math.min((dock.clientWidth - 150 - 9 * 8) / 10, viewH() * 0.075), 34, 66));
  document.documentElement.style.setProperty("--hand-w", `${handW}px`);
  const board = $("board");
  const rows = board.querySelector(".row-cards");
  if (!rows) return;
  const byW = ((rows.clientWidth - 5 * 6) / 6) * 1.42;
  let h;
  if (narrow()) h = Math.min(byW, 84);
  else {
    const byH = (board.clientHeight - 3 * 6) / 4 - 10;
    h = Math.min(byH, byW, 160);
  }
  h = Math.max(44, Math.floor(h));
  board.style.setProperty("--card-h", `${h}px`);
  board.style.setProperty("--card-w", `${Math.floor(h / 1.42)}px`);
}

function setUrl(id) {
  history.replaceState(null, "", id ? `?session=${id}` : location.pathname);
  if (id) store.set("souffleur:last", id);
}

// --- 1. Configuration ---------------------------------------------------------------
function advisorInfo(spec) {
  const model = spec.split("?")[0].split("/").slice(-2, -1)[0];
  if (spec.startsWith("search:"))
    return { group: "Conseiller qui simule", label: `${model} · simulation`, help: "Simule des fins de partie pour chaque carte candidate (environ 2 s par conseil). Le plus fort au classement Elo, nettement en paquet réduit." };
  if (spec.startsWith("rl:")) return { group: "Réseau seul", label: `${model} · réseau`, help: "Le réseau entraîné répond instantanément, sans simulation. À 104 cartes, aussi fort que la simulation." };
  const h = { counting: "Compte des cartes", smallest_gap: "Plus petit écart", random: "Au hasard" };
  return { group: "Heuristiques", label: h[spec] || spec, help: "Règle simple, utile comme point de comparaison." };
}

let draftNames = store.get("souffleur:names", []);
const playersValue = () => clamp(Math.round(+$("players").value) || 4, 2, 10);

const modeValue = () => document.querySelector('#mode [aria-checked="true"]').dataset.value;
const draftName = (p) => draftNames[p] || (p === 0 ? "Toi" : String(p)); // sans prénom, la pastille porte le numéro du siège
const seatTag = (p, n) => (p === 0 ? "Ta place" : n === 2 ? "En face" : p === 1 ? "À ta gauche" : p === n - 1 ? "À ta droite" : `Siège ${p}`);

// Une place par joueur, autour du paquet. On garde les places existantes (et le focus) : seules celles
// qui arrivent sont animées, les autres glissent à leur nouvel emplacement.
function renderSetup() {
  const n = playersValue();
  const ring = $("as-ring");
  const first = !ring.querySelector(".as-seat");
  ring.querySelectorAll(".as-seat").forEach((el) => +el.dataset.p >= n && el.remove());
  for (let p = 0; p < n; p++) {
    let el = ring.querySelector(`.as-seat[data-p="${p}"]`);
    if (!el) {
      el = document.createElement("label");
      el.className = `as-seat${p === 0 ? " me" : ""}`;
      el.dataset.p = p;
      el.style.setProperty("--c", colorOf(p));
      el.innerHTML = `${avatar(p, draftName(p))}<span class="s-txt"><input maxlength="18" autocomplete="off" placeholder="${p === 0 ? "Toi" : `Joueur ${p + 1}`}" value="${esc(draftNames[p] || "")}" aria-label="Nom du joueur ${p + 1}"><span class="s-tag"></span></span>`;
      el.querySelector("input").addEventListener("input", (e) => {
        draftNames[p] = e.target.value;
        el.querySelector(".avatar").outerHTML = avatar(p, draftName(p));
      });
      ring.appendChild(el);
      if (!first && !motion.matches) {
        el.classList.add("enter");
        el.addEventListener("animationend", () => el.classList.remove("enter"), { once: true });
      }
    }
    el.querySelector(".s-tag").textContent = seatTag(p, n);
  }
  placeSeats();
  renderDeck();
}

// Combien de places sur chaque bord, dans l'ordre des aiguilles d'une montre à partir de ta gauche :
// [côté gauche, haut, côté droit]. Symétrique pour chaque nombre de joueurs.
const EDGES = { 1: [0, 1, 0], 2: [0, 2, 0], 3: [1, 1, 1], 4: [1, 2, 1], 5: [1, 3, 1], 6: [2, 2, 2], 7: [2, 3, 2], 8: [3, 2, 3], 9: [3, 3, 3] };
const SEAT_GAP = 14; // entre deux places, et entre une place et la table

function placeSeats() {
  const ring = $("as-ring");
  const seats = [...ring.querySelectorAll(".as-seat")].sort((a, b) => a.dataset.p - b.dataset.p);
  if (narrow() || !ring.offsetParent || !seats.length) {
    for (const v of ["--it", "--ib", "--is"]) ring.style.removeProperty(v);
    return;
  }
  const k = seats.length - 1;
  const [l, t, r] = EDGES[k];
  const edges = [...Array(l).fill("l"), ...Array(t).fill("t"), ...Array(r).fill("r")];
  seats.forEach((el, p) => el.classList.toggle("v", p > 0 && edges[p - 1] !== "t"));
  const pad = parseFloat(getComputedStyle(ring).paddingLeft) || 0;
  const W = ring.clientWidth - 2 * pad;
  const H = ring.clientHeight - 2 * pad;
  // Places du haut et du bas : aussi larges que possible (jusqu'à 240 px) sans déborder de la rangée.
  const sw = Math.floor(clamp((W - (t - 1) * SEAT_GAP) / Math.max(t, 1), 150, 240));
  ring.style.setProperty("--sw", `${sw}px`);
  const sh = seats[0].offsetHeight;
  const it = t ? sh + SEAT_GAP : 0;
  // Places des côtés : 120 px de haut, moins si la fenêtre est basse et qu'il y en a trois par côté.
  const room = H - it - sh - SEAT_GAP;
  const vh = Math.floor(clamp((room - (l - 1) * SEAT_GAP) / Math.max(l, 1), 76, 120));
  ring.style.setProperty("--vh", `${vh}px`);
  ring.classList.toggle("tight", vh < 110);
  const vw = seats.find((el) => el.classList.contains("v"))?.offsetWidth || 0;
  const is = l ? vw + SEAT_GAP : 0;
  const ib = sh + SEAT_GAP;
  const put = (el, x, y) => {
    el.style.setProperty("--x", `${pad + x}px`);
    el.style.setProperty("--y", `${pad + y}px`);
  };
  // Une rangée de places centrée sur `mid`, serrées à SEAT_GAP les unes des autres.
  const spread = (count, size, mid) => Array.from({ length: count }, (_, i) => mid + (i - (count - 1) / 2) * (size + SEAT_GAP));
  const midY = (it + H - ib) / 2;
  const xsTop = spread(t, sw, W / 2);
  const ysSide = spread(l, vh, midY);
  let iT = 0, il = 0, ir = 0;
  seats.forEach((el, p) => {
    if (p === 0) return put(el, W / 2, H - sh / 2);
    const e = edges[p - 1];
    if (e === "t") put(el, xsTop[iT++], sh / 2);
    else if (e === "l") put(el, vw / 2, ysSide[l - 1 - il++]); // le côté gauche se remonte
    else put(el, W - vw / 2, ysSide[ir++]); // le côté droit se descend
  });
  ring.style.setProperty("--it", `${pad + it}px`);
  ring.style.setProperty("--ib", `${pad + ib}px`);
  ring.style.setProperty("--is", `${pad + is}px`);
}

// Le paquet : les 104 cartes par dizaines ; en mode réduit, celles au-delà de 10n + 4 sont en creux.
const HEAD_WORD = (h) => `tête${h > 1 ? "s" : ""}`;
function renderDeck() {
  const n = playersValue();
  const reduced = modeValue() === "reduced";
  const max = reduced ? 10 * n + 4 : 104;
  const map = $("deckmap");
  if (!map.children.length)
    map.innerHTML = Array.from({ length: 104 }, (_, i) => `<i data-pen="${penOf(i + 1)}">${i + 1}</i>`).join("");
  [...map.children].forEach((el, i) => el.classList.toggle("out", i >= max));
  $("deck-n").textContent = max;
  const count = { 1: 0, 2: 0, 3: 0, 5: 0, 7: 0 };
  for (let c = 1; c <= max; c++) count[penOf(c)]++;
  const total = Object.entries(count).reduce((a, [h, k]) => a + h * k, 0);
  $("deck-sub").innerHTML = reduced
    ? `de 1 à ${max} · <b>${total}</b>${HEAD} en jeu`
    : `${10 * n + 4} distribuées · ${104 - 10 * n - 4} jamais vues`;
  $("deck-legend").innerHTML =
    Object.entries(count)
      .filter(([, k]) => k)
      .map(([h, k]) => `<button type="button" data-pen="${h}" title="${k} carte${k > 1 ? "s" : ""} à ${h} ${HEAD_WORD(+h)}"><span class="sw">${h}${HEAD}</span><b>× ${k}</b></button>`)
      .join("");
}
function focusPen(pen) {
  const map = $("deckmap");
  if (pen) map.dataset.focus = pen;
  else delete map.dataset.focus;
  [...map.children].forEach((el) => el.classList.toggle("hl", !!pen && el.dataset.pen === pen && !el.classList.contains("out")));
}

async function startGame() {
  const n = playersValue();
  const config = {
    n_players: n,
    mode: document.querySelector('#mode [aria-checked="true"]').dataset.value,
    target_score: Math.max(1, Math.round(+$("target").value) || 66),
    advisor: $("advisor").value,
  };
  $("start").disabled = true;
  try {
    S = await api("/api/assist", config);
  } catch (e) {
    toast(e.message);
    $("start").disabled = false;
    return;
  }
  $("start").disabled = false;
  store.set("souffleur:names", draftNames);
  meta = { names: Array.from({ length: n }, (_, p) => draftNames[p] || ""), log: [], config };
  saveMeta();
  setUrl(S.id);
  goDeal();
}

// --- 2. Donne -------------------------------------------------------------------------
const joinTurn = () => ($("join").open ? clamp(Math.round(+$("in-turn").value) || 1, 1, HAND) : 1);
const capOf = (k) => (k === "hand" ? HAND - joinTurn() + 1 : N_ROWS);

function goDeal(prefill = null) {
  const midRound = S.phase === "choose_cards" || S.phase === "choose_row";
  const roundNo = isOver() ? S.round + 1 : Math.max(S.round, 1);
  deal = { hand: [...(prefill?.hand || [])].sort((a, b) => a - b), rows: [...(prefill?.rows || [])], active: "hand" };
  $("deal-eyebrow").textContent = `Manche ${roundNo}`;
  $("deal-title").textContent = midRound ? "Corriger la donne" : roundNo === 1 ? "La première donne" : "Nouvelle donne";
  $("back-to-play").hidden = !midRound;
  $("deal-error").textContent = "";
  $("join").open = !!prefill?.turn;
  $("in-turn").value = (prefill?.turn || 0) + 1;
  $("in-played").value = (prefill?.played || []).join(" ");
  const before = S.scores; // en cours de manche, ce sont les scores d'avant la manche
  $("score-inputs").innerHTML = Array.from({ length: S.n_players }, (_, p) =>
    `<label>${avatar(p)}<span class="nm">${esc(nameOf(p))}</span><input type="number" min="0" inputmode="numeric" data-p="${p}" value="${before[p] ?? 0}"></label>`
  ).join("");
  $("scores-sum").textContent = S.scores.some((x) => x) ? `· ${S.scores.join(" / ")}` : "· tous à 0";
  const picker = $("picker");
  picker.innerHTML = "";
  for (let c = 1; c <= deckSize(); c++) {
    const t = document.createElement("button");
    t.type = "button";
    t.className = "tile";
    t.dataset.pen = penOf(c);
    t.dataset.card = c;
    t.textContent = c;
    t.setAttribute("aria-label", `Carte ${c}`);
    t.addEventListener("click", () => toggleCard(c));
    picker.appendChild(t);
  }
  setActive("hand");
  syncQuick("hand");
  syncQuick("rows");
  renderDeal();
  show("deal");
}

function setActive(k) {
  deal.active = k;
  document.querySelectorAll(".tray").forEach((t) => {
    t.classList.toggle("active", t.dataset.tray === k);
    t.setAttribute("aria-pressed", t.dataset.tray === k);
  });
  $("picker-target").textContent = k === "hand" ? "ma main" : "le plateau";
}

function toggleCard(c) {
  for (const k of ["hand", "rows"]) {
    const i = deal[k].indexOf(c);
    if (i >= 0) {
      deal[k].splice(i, 1);
      setActive(k);
      syncQuick(k);
      return renderDeal();
    }
  }
  let k = deal.active;
  if (deal[k].length >= capOf(k)) {
    const other = k === "hand" ? "rows" : "hand";
    if (deal[other].length >= capOf(other)) return toast("Main et plateau sont complets : touche une carte pour la retirer.");
    k = other;
    setActive(k);
  }
  deal[k].push(c);
  if (k === "hand") deal.hand.sort((a, b) => a - b);
  if (k === "hand" && deal.hand.length === capOf("hand") && deal.rows.length < N_ROWS) setActive("rows");
  syncQuick(k);
  renderDeal();
}

function syncQuick(k) {
  $(`quick-${k}`).value = deal[k].join(" ");
}

function readQuick(k) {
  const other = k === "hand" ? "rows" : "hand";
  const seen = new Set(deal[other]);
  const out = [];
  for (const c of parseCards($(`quick-${k}`).value)) {
    if (c < 1 || c > deckSize() || seen.has(c)) continue;
    seen.add(c);
    out.push(c);
  }
  deal[k] = out.slice(0, capOf(k));
  if (k === "hand") deal.hand.sort((a, b) => a - b);
  renderDeal();
}

function renderDeal() {
  for (const k of ["hand", "rows"]) {
    const cap = capOf(k);
    const tray = $(`tray-${k}`);
    tray.innerHTML = "";
    for (const c of deal[k]) {
      const card = cardEl(c);
      card.title = "Retirer";
      card.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleCard(c);
      });
      tray.appendChild(card);
    }
    for (let i = deal[k].length; i < cap; i++) tray.insertAdjacentHTML("beforeend", '<span class="ghost-slot"></span>');
    $(`count-${k}`).textContent = `${deal[k].length} / ${cap}`;
    tray.closest(".tray").classList.toggle("full", deal[k].length === cap);
  }
  const inHand = new Set(deal.hand);
  const inRows = new Set(deal.rows);
  for (const t of $("picker").children) {
    const c = +t.dataset.card;
    t.classList.toggle("in-hand", inHand.has(c));
    t.classList.toggle("in-rows", inRows.has(c));
  }
}

async function startRound() {
  const err = $("deal-error");
  if (deal.hand.length !== capOf("hand")) return (err.textContent = `Il faut ${capOf("hand")} cartes en main (${deal.hand.length} saisies).`);
  if (deal.rows.length !== N_ROWS) return (err.textContent = `Il faut ${N_ROWS} cartes sur le plateau (${deal.rows.length} saisies).`);
  const body = {
    hand: deal.hand,
    rows: deal.rows,
    played: $("join").open ? parseCards($("in-played").value) : [],
    turn: joinTurn() - 1,
    scores: [...$("score-inputs").querySelectorAll("input")].map((i) => Math.max(0, Math.round(+i.value) || 0)),
  };
  $("start-round").disabled = true;
  try {
    S = await api(`/api/assist/${S.id}/round`, body);
  } catch (e) {
    err.textContent = e.message;
    return;
  } finally {
    $("start-round").disabled = false;
  }
  meta.log.push({ t: "round", body });
  saveMeta();
  selected = null;
  anim = null;
  oppKey = null;
  goPlay();
}

// --- 3. Jeu : rendu ----------------------------------------------------------------------
function goPlay() {
  show("play");
  if (S.phase === "choose_row" && !anim) resumePending();
  render();
  if (needsSuggestion()) prefetchSuggestion();
}

function render() {
  renderTableHead();
  renderBoard();
  renderPrompt();
  const over = isOver();
  const turnOn = !anim && S.phase === "choose_cards";
  $("turn-panel").classList.toggle("ghosted", !turnOn);
  if (!turnOn) closePick();
  $("reveal").hidden = !anim;
  $("round-banner").hidden = !!anim || !over;
  $("redeal").hidden = over;
  if (over && !anim) {
    $("banner-eyebrow").textContent = S.phase === "game_over" ? "Partie terminée" : `Manche ${S.round} terminée`;
    $("banner-title").textContent = S.phase === "game_over" ? winnersText() : `Prochaine étape : la donne de la manche ${S.round + 1}`;
    $("next-round").textContent = S.phase === "game_over" ? "Nouvelle partie →" : "Donne suivante →";
  }
  if (turnOn) {
    renderHand();
    renderOpponents();
  }
  renderAdvisor();
  renderScores();
  renderJournal();
}

function renderTableHead() {
  $("table-round").textContent = `Manche ${S.round}`;
  const now = anim ? anim.turn : Math.min(S.turn + 1, HAND); // tour affiché (1..10)
  $("table-turn").textContent = isOver() && !anim ? "terminée" : `Tour ${now} / ${HAND}`;
  const doneTurns = isOver() && !anim ? HAND : now - 1;
  $("turn-pips").innerHTML = Array.from({ length: HAND }, (_, i) => `<i class="${i < doneTurns ? "done" : i === doneTurns && !isOver() ? "now" : ""}"></i>`).join("");
  $("unseen").textContent = `${S.unseen} cartes encore cachées`;
}

function rowRange(rows, i) {
  const last = rows[i].at(-1);
  const higher = rows.map((r) => r.at(-1)).filter((x) => x > last);
  const hi = higher.length ? Math.min(...higher) - 1 : deckSize();
  return hi > last ? (hi === last + 1 ? `${hi}` : `${last + 1}–${hi}`) : "—";
}

function waitingChoice() {
  return anim?.waiting && S.phase === "choose_row" ? S.pending : null;
}

function renderBoard() {
  const rows = anim ? anim.rows : S.rows;
  const el = $("board");
  el.innerHTML = "";
  const pending = busy ? null : waitingChoice();
  const sugRow = pending?.player === 0 && suggestion?.decision === "row" ? suggestion.best : null;
  rows.forEach((row, i) => {
    const r = document.createElement("div");
    r.className = "row";
    r.dataset.row = i;
    if (row.length >= ROW_LIMIT) r.classList.add("full");
    const pen = rowPenalty(row);
    r.innerHTML = `<div class="row-id"><b>R${i + 1}</b><span class="row-heads${pen >= 5 ? " hot" : ""}" title="${pen} tête${pen > 1 ? "s" : ""}">${pen}${HEAD}</span></div><div class="row-cards"></div>`;
    const cards = r.querySelector(".row-cards");
    row.forEach((c) => cards.appendChild(cardEl(c)));
    for (let k = row.length; k < ROW_LIMIT; k++) cards.appendChild(slotEl(false));
    cards.appendChild(slotEl(true));
    if (row.length) {
      r.insertAdjacentHTML(
        "beforeend",
        `<span class="row-range" title="Cartes qui viendraient se poser ici"><b>${rowRange(rows, i)}</b>${row.length >= ROW_LIMIT ? "pleine : la 6e ramasse" : "s'y posent"}</span>`
      );
    }
    if (pending) {
      r.classList.add("choosable");
      r.tabIndex = 0;
      r.setAttribute("role", "button");
      r.setAttribute("aria-label", `Rangée ${i + 1}, ${pen} têtes`);
      r.insertAdjacentHTML("beforeend", `<button class="take" type="button" tabindex="-1">Ramasser · ${pen}${HEAD}</button>`);
      r.addEventListener("click", () => chooseRow(i));
      r.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), chooseRow(i)));
      if (sugRow === i) r.classList.add("suggested");
    }
    el.appendChild(r);
  });
  layout();
}

function renderPrompt() {
  const el = $("prompt");
  const p = waitingChoice();
  if (!p || busy) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  el.innerHTML = "";
  el.appendChild(cardEl(p.card));
  const who = p.player === 0 ? "Ta carte" : `Le ${p.card} de <b>${esc(nameOf(p.player))}</b>`;
  let advice = "";
  if (p.player === 0 && suggestion?.decision === "row") advice = ` Conseil : <b>R${suggestion.best + 1}</b> (${suggestion.rows[suggestion.best]} têtes).`;
  el.insertAdjacentHTML(
    "beforeend",
    `<p>${who} est plus ${p.player === 0 ? "basse" : "bas"} que toutes les rangées. ${p.player === 0 ? "Choisis la rangée que tu ramasses." : "Touche la rangée qu'il ou elle ramasse."}${advice}</p><button class="btn ghost small" type="button" data-undo title="Une carte mal saisie ? Revenir sur la saisie du tour">↶ Corriger</button>`
  );
  el.querySelector("[data-undo]").addEventListener("click", undo);
}

function renderStrip(plays = null) {
  const strip = $("strip");
  strip.innerHTML = "";
  const last = S.history.at(-1);
  if (!last) {
    $("strip-label").textContent = "Cartes du tour";
    strip.className = "strip";
    strip.innerHTML = '<span class="strip-empty">Les cartes révélées s\'afficheront ici.</span>';
    return;
  }
  $("strip-label").textContent = "Tour précédent";
  strip.className = "strip recap";
  for (const { p, c } of plays || sortedPlays(last.cards)) strip.appendChild(stripItem(p, cardEl(c)));
}

const sortedPlays = (cards) => Object.entries(cards).map(([p, c]) => ({ p: +p, c })).sort((a, b) => a.c - b.c);

function stripItem(p, card) {
  const it = document.createElement("div");
  it.className = `item${p === 0 ? " me" : ""}`;
  it.appendChild(card);
  it.insertAdjacentHTML("beforeend", `<span class="who">${esc(nameOf(p))}</span>`);
  return it;
}

function renderHand() {
  const el = $("hand");
  const key = `${S.id}|${S.round}|${S.turn}`;
  const fresh = key !== handKey;
  handKey = key;
  el.innerHTML = "";
  const locked = busy || !!anim || S.phase !== "choose_cards";
  el.classList.toggle("locked", locked);
  const sug = suggestion?.decision === "card" ? suggestion : null;
  const by = Object.fromEntries((sug?.cards || []).map((x) => [x.card, x]));
  S.hand.forEach((c, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "opt";
    b.style.animationDelay = `${i * 35}ms`;
    if (!fresh) b.style.animation = "none";
    if (c === selected) b.classList.add("selected");
    if (sug?.best === c) b.classList.add("best");
    b.setAttribute("aria-pressed", c === selected);
    b.appendChild(cardEl(c));
    const m = document.createElement("span");
    m.className = "meta";
    const info = by[c];
    if (info?.heads !== undefined) {
      m.textContent = signed(info.heads);
      m.title = `Bilan estimé : ${signed(info.heads)} têtes ± ${fmt(info.std_err)}`;
    } else if (info?.prior !== undefined) {
      m.textContent = pct(info.prior);
      m.title = "Probabilité donnée par le réseau";
    } else if (sug?.kind === "search") {
      m.textContent = "non simulée";
      m.classList.add("off");
      m.title = "Le réseau la juge peu prometteuse : elle n'a pas été simulée";
    }
    b.appendChild(m);
    b.addEventListener("click", () => {
      if (locked) return;
      selected = c;
      renderHand();
      renderAdvisor();
      validateOpps();
    });
    el.appendChild(b);
  });
  $("hand-note").textContent = selected !== null ? `Tu poses le ${selected}.` : "Touche la carte que tu poses.";
}

function renderOpponents() {
  const key = `${S.id}|${S.round}|${S.turn}`;
  const el = $("opponents");
  if (key !== oppKey || oppPrefill) {
    oppKey = key;
    el.innerHTML = "";
    closePick();
    for (let p = 1; p < S.n_players; p++) {
      const box = document.createElement("div");
      box.className = "opp";
      box.dataset.p = p;
      box.style.setProperty("--c", colorOf(p));
      box.innerHTML = `<button type="button" class="seat" aria-haspopup="dialog" aria-label="Choisir la carte de ${esc(nameOf(p))}"><span class="seat-num"></span></button><input type="hidden"><span class="seat-name"><i></i><span class="who">${esc(nameOf(p))}</span><span class="why"></span></span>`;
      const inp = box.querySelector("input");
      if (oppPrefill?.[p] !== undefined) inp.value = oppPrefill[p];
      inp.addEventListener("input", validateOpps);
      const seat = box.querySelector(".seat");
      seat.addEventListener("click", () => (pick?.p === p ? closePick(true) : openPick(p)));
      seat.addEventListener("keydown", (e) => {
        if (/^\d$/.test(e.key)) {
          e.preventDefault();
          openPick(p, e.key);
        } else if (e.key === "Backspace" || e.key === "Delete") {
          e.preventDefault();
          setOpp(p, "");
        }
      });
      el.appendChild(box);
    }
    oppPrefill = null;
  }
  validateOpps();
}

// --- Sélecteur de carte adverse (popover) ----------------------------------------------------
let pick = null; // { p, buf, t }
const PICK_COLS = 10;
const oppBox = (p) => $("opponents").querySelector(`.opp[data-p="${p}"]`);
const oppValue = (p) => parseCards(oppBox(p)?.querySelector("input").value || "")[0];

function setOpp(p, c) {
  oppBox(p).querySelector("input").value = c ?? "";
  validateOpps();
  $("turn-error").textContent = "";
}

function openPick(p, typed = "") {
  if (busy || anim || S.phase !== "choose_cards" || !oppBox(p)) return;
  const pop = $("pick");
  const known = knownCards();
  const onBoard = new Set(S.rows.flat());
  const cur = oppValue(p);
  const owners = new Map();
  for (let q = 1; q < S.n_players; q++) {
    const v = q !== p ? oppValue(q) : undefined;
    if (v !== undefined) owners.set(v, q);
  }
  document.querySelectorAll(".opp.open").forEach((b) => b.classList.remove("open"));
  oppBox(p).classList.add("open");
  pick = { p, buf: "", t: 0 };
  pop.style.setProperty("--c", colorOf(p));
  pop.setAttribute("aria-label", `Carte jouée par ${nameOf(p)}`);
  pop.innerHTML = `<div class="pick-head"><i></i><span class="pick-title">Carte de <b>${esc(nameOf(p))}</b></span><span class="pick-typed" aria-live="polite"></span><button type="button" class="pick-x" aria-label="Fermer">×</button></div><div class="pick-grid"></div><div class="pick-foot"><span class="pick-legend"><span><i class="lg mine"></i>ta main</span><span><i class="lg seen"></i>déjà jouée</span>${owners.size ? '<span><i class="lg other"></i>prise par un autre</span>' : ""}</span>${cur !== undefined ? '<button type="button" class="pick-clear">Effacer</button>' : ""}</div>`;
  const grid = pop.querySelector(".pick-grid");
  grid.style.setProperty("--cols", PICK_COLS);
  for (let c = 1; c <= deckSize(); c++) {
    const t = document.createElement("button");
    t.type = "button";
    t.className = "pt";
    t.dataset.card = c;
    t.dataset.pen = penOf(c);
    t.textContent = c;
    let why = "";
    if (S.hand.includes(c)) [why, t.className] = ["dans ta main", "pt used mine"];
    else if (known.has(c)) [why, t.className] = [onBoard.has(c) ? "sur le plateau" : "déjà jouée cette manche", "pt used"];
    if (why) t.setAttribute("aria-disabled", "true");
    const q = owners.get(c);
    if (q !== undefined) {
      t.classList.add("taken");
      t.style.setProperty("--tc", colorOf(q));
      why = `prise par ${nameOf(q)}, la choisir la lui retire`;
    }
    if (c === cur) {
      t.classList.add("cur");
      t.setAttribute("aria-pressed", "true");
    }
    t.title = why ? `${c} : ${why}` : String(c);
    t.addEventListener("click", () => !t.classList.contains("used") && choosePick(c));
    grid.appendChild(t);
  }
  pop.querySelector(".pick-x").addEventListener("click", () => closePick(true));
  pop.querySelector(".pick-clear")?.addEventListener("click", () => {
    setOpp(p, "");
    closePick(true);
  });
  pop.hidden = false;
  placePick();
  pop.classList.remove("in");
  void pop.offsetWidth;
  pop.classList.add("in");
  (grid.querySelector(".pt.cur") || pop).focus({ preventScroll: true });
  setTyped("");
  if (typed) typeDigit(typed);
}

function placePick() {
  if (!pick) return;
  const pop = $("pick");
  const seat = oppBox(pick.p)?.querySelector(".seat");
  pop.classList.toggle("sheet", narrow());
  if (narrow() || !seat) {
    pop.style.left = pop.style.top = "";
    return;
  }
  const r = box(seat);
  const w = pop.offsetWidth;
  const h = pop.offsetHeight;
  const left = clamp(r.left + r.width / 2 - w / 2, 8, viewW() - w - 8);
  let top = r.top - h - 12;
  const below = top < 8;
  if (below) top = clamp(r.bottom + 12, 8, viewH() - h - 8);
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
  pop.style.setProperty("--ax", `${clamp(r.left + r.width / 2 - left, 18, w - 18)}px`);
  pop.classList.toggle("below", below);
}

function closePick(refocus = false) {
  const pop = $("pick");
  if (!pop || pop.hidden) return;
  const p = pick?.p;
  pop.hidden = true;
  pick = null;
  document.querySelectorAll(".opp.open").forEach((b) => b.classList.remove("open"));
  if (refocus && p !== undefined) oppBox(p)?.querySelector(".seat").focus({ preventScroll: true });
}

function choosePick(c) {
  const { p } = pick;
  for (let q = 1; q < S.n_players; q++) if (q !== p && oppValue(q) === c) setOpp(q, "");
  setOpp(p, c);
  closePick();
  // Enchaîne sur le joueur suivant qui n'a pas encore de carte.
  const n = S.n_players - 1;
  let next = null;
  for (let k = 1; k <= n && next === null; k++) {
    const q = ((p - 1 + k) % n) + 1;
    if (q !== p && oppValue(q) === undefined) next = q;
  }
  if (next !== null) setTimeout(() => !pick && openPick(next), motion.matches ? 0 : 160);
  else $("submit-turn").focus({ preventScroll: true });
}

function setTyped(buf) {
  const el = $("pick").querySelector(".pick-typed");
  el.textContent = buf || "Tape le numéro ou clique";
  el.classList.toggle("on", !!buf);
}

function typeDigit(d) {
  const now = Date.now();
  if (now - pick.t > 1500 || pick.buf.length >= 3) pick.buf = "";
  pick.t = now;
  let buf = pick.buf + d;
  if (+buf > deckSize() || +buf < 1) buf = +d >= 1 ? d : "";
  pick.buf = buf;
  setTyped(buf);
  const t = buf && $("pick").querySelector(`.pt[data-card="${+buf}"]`);
  if (!t) return;
  t.focus({ preventScroll: true });
  // Plus aucun numéro plus long possible : on valide directement.
  if (+buf * 10 > deckSize() && !t.classList.contains("used")) choosePick(+buf);
}

function pickKeydown(e) {
  if (!pick) return;
  if (e.key === "Escape") {
    e.preventDefault();
    return closePick(true);
  }
  if (/^\d$/.test(e.key)) {
    e.preventDefault();
    return typeDigit(e.key);
  }
  if (e.key === "Backspace" || e.key === "Delete") {
    e.preventDefault();
    if (pick.buf) {
      pick.buf = pick.buf.slice(0, -1);
      setTyped(pick.buf);
    } else {
      const p = pick.p;
      setOpp(p, "");
      closePick(true);
    }
    return;
  }
  if (e.key === "Enter" && pick.buf) {
    e.preventDefault();
    const t = $("pick").querySelector(`.pt[data-card="${+pick.buf}"]`);
    if (t && !t.classList.contains("used")) choosePick(+pick.buf);
    return;
  }
  const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -PICK_COLS, ArrowDown: PICK_COLS }[e.key];
  if (step) {
    e.preventDefault();
    const tiles = [...$("pick").querySelectorAll(".pt")];
    const i = tiles.indexOf(document.activeElement);
    const j = i < 0 ? 0 : clamp(i + step, 0, tiles.length - 1);
    tiles[j].focus({ preventScroll: true });
    pick.buf = "";
    setTyped("");
  }
}

/** Cartes qu'aucun adversaire ne peut plus jouer : ma main et tout ce qui a été révélé cette manche, d'après le
 *  serveur (le plateau de départ en fait partie, même une fois la rangée ramassée). */
function knownCards() {
  return new Set([...S.hand, ...(S.seen ?? [])]);
}

/** Vérifie les cartes adverses saisies ; renvoie la première case fautive (ou vide), ou null si tout va bien. */
function validateOpps() {
  const boxes = [...$("opponents").querySelectorAll(".opp")];
  if (!boxes.length) return null;
  const known = knownCards();
  const vals = boxes.map((b) => parseCards(b.querySelector("input").value)[0]);
  let firstBad = null;
  boxes.forEach((b, i) => {
    const c = vals[i];
    let why = ""; // phrase complète (message, info-bulle)
    let short = ""; // libellé court sous la carte
    if (c === undefined) why = null;
    else if (c < 1 || c > deckSize()) [why, short] = [`hors paquet (1 à ${deckSize()})`, "hors paquet"];
    else if (S.hand.includes(c)) [why, short] = ["c'est une de tes cartes", "dans ta main"];
    else if (known.has(c)) [why, short] = ["déjà vue cette manche", "déjà vue"];
    else if (vals.indexOf(c) !== i) [why, short] = ["saisie deux fois", "en double"];
    b.classList.toggle("bad", !!why);
    b.classList.toggle("ok", why === "");
    b.dataset.why = why || "";
    b.querySelector(".why").textContent = short;
    b.title = why ? `${nameOf(+b.dataset.p)} : ${why}` : nameOf(+b.dataset.p);
    // L'emplacement devient une carte dès que le numéro existe dans le paquet.
    const seat = b.querySelector(".seat");
    const real = c !== undefined && c >= 1 && c <= deckSize();
    seat.querySelector(".seat-num").textContent = real ? "" : c ?? "";
    seat.classList.toggle("filled", real);
    if (real && seat.dataset.card !== String(c)) {
      seat.dataset.card = c;
      seat.querySelector(".card")?.remove();
      seat.appendChild(cardEl(c));
      seat.classList.remove("pop");
      void seat.offsetWidth;
      seat.classList.add("pop");
    } else if (!real) {
      delete seat.dataset.card;
      seat.querySelector(".card")?.remove();
    }
    if (why !== "" && firstBad === null) firstBad = b;
  });
  return firstBad;
}

// --- Conseil ---------------------------------------------------------------------------
const sugKey = () => `${S.id}|${S.round}|${S.turn}|${S.phase}|${S.pending?.card ?? ""}`;
const needsSuggestion = () => S.phase === "choose_cards" || (S.phase === "choose_row" && S.pending?.player === 0);

function prefetchSuggestion() {
  const key = sugKey();
  if (sugPromiseKey === key) return;
  sugPromiseKey = key;
  suggestion = null;
  sugKeyLoaded = null;
  api(`/api/assist/${S.id}/suggest`)
    .then((r) => {
      if (sugKey() !== key) return;
      suggestion = r;
      sugKeyLoaded = key;
      if (r.decision === "card" && (selected === null || !S.hand.includes(selected))) selected = r.best;
    })
    .catch((e) => {
      if (sugKey() !== key) return;
      suggestion = { error: e.message };
      sugKeyLoaded = key;
      sugPromiseKey = null;
    })
    .finally(() => {
      if (sugKey() !== key || !$("screen-play").offsetParent) return;
      renderAdvisor();
      if (!$("turn-panel").classList.contains("ghosted")) renderHand();
      if (waitingChoice()) {
        renderBoard();
        renderPrompt();
      }
    });
}

function renderAdvisor() {
  const el = $("advisor-panel");
  const info = advisorInfo(S.advisor);
  const head = `<div class="adv-head"><p class="eyebrow">Le conseil</p><span class="chip" title="${esc(S.advisor)}">${esc(info.label)}</span></div>`;
  const pending = waitingChoice();
  let body;
  if (isOver() && !anim) {
    body = `<p class="idle">${S.phase === "game_over" ? "La partie est finie. Bravo à toute la table !" : "Manche terminée. Saisis la nouvelle donne pour retrouver les conseils."}</p>`;
  } else if (pending && pending.player !== 0) {
    body = `<p class="idle">${esc(nameOf(pending.player))} a posé une carte trop basse : touche sur le plateau la rangée qu'il ou elle ramasse.</p>`;
  } else if (anim && !pending && !(S.phase === "choose_cards" && sugKeyLoaded === sugKey())) {
    body = `<p class="idle">Les cartes se posent…</p>`;
  } else if (!needsSuggestion()) {
    body = `<p class="idle">En attente.</p>`;
  } else if (sugKeyLoaded !== sugKey() || !suggestion) {
    const search = S.advisor.startsWith("search:");
    body = `<div class="thinking"><div class="shuffle">${'<div class="tc-back"></div>'.repeat(3)}</div><p>${search ? "Le conseiller imagine les mains adverses et simule la suite…" : "Le conseiller réfléchit…"}</p></div>`;
  } else if (suggestion.error) {
    body = `<p class="error">${esc(suggestion.error)}</p><button class="btn ghost" type="button" data-retry>Réessayer</button>`;
  } else if (suggestion.decision === "row") {
    body = rowAdvice(suggestion);
  } else {
    body = cardAdvice(suggestion);
  }
  // On ne rejoue l'entrée du conseil que s'il change (pas à chaque sélection de carte).
  const key = `${sugKeyLoaded}|${body.length > 0 && suggestion ? suggestion.best : ""}|${!!pending}|${isOver()}`;
  el.classList.toggle("still", key === renderAdvisor.key);
  renderAdvisor.key = key;
  el.innerHTML = head + body;
  const big = el.querySelector("[data-big]");
  if (big) big.replaceWith(cardEl(+big.dataset.big));
  el.querySelectorAll(".cand[data-card]").forEach((row) =>
    row.addEventListener("click", () => {
      if (S.phase !== "choose_cards" || anim) return;
      selected = +row.dataset.card;
      renderHand();
      renderAdvisor();
    })
  );
  el.querySelectorAll(".cand[data-row]").forEach((row) => row.addEventListener("click", () => chooseRow(+row.dataset.row)));
  el.querySelector("[data-retry]")?.addEventListener("click", () => {
    sugPromiseKey = null;
    prefetchSuggestion();
    renderAdvisor();
  });
}

function rowAdvice(s) {
  const max = Math.max(...s.rows, 1);
  const list = s.rows
    .map(
      (h, i) =>
        `<div class="cand${i === s.best ? " best" : ""}" data-row="${i}"><span class="n">R${i + 1}</span><span class="track"><span class="fill" style="width:${(h / max) * 100}%"></span></span><span class="v">${h}${HEAD}</span><span class="p"></span></div>`
    )
    .join("");
  return `<div class="adv-main"><div><p class="adv-say">Ramasse la <b>R${s.best + 1}</b></p>
    <dl class="kpis"><div class="kpi"><dt>Têtes ramassées</dt><dd>${s.rows[s.best]}${HEAD}</dd></div></dl></div></div>
    <div class="cands"><div class="cands-head"><span>Rangées</span><span>têtes</span></div>${list}</div>
    <p class="adv-foot">Le choix tient compte de ce que la rangée laissée en place offre aux autres.</p>`;
}

function cardAdvice(s) {
  const cards = s.cards || [];
  const best = cards.find((c) => c.card === s.best);
  const mine = selected !== null && selected !== s.best ? cards.find((c) => c.card === selected) : null;
  let kpis = "";
  let verdict = "";
  let list = "";
  let foot = "";
  if (s.kind === "search" && best) {
    const net = cards.reduce((a, b) => (b.prior > a.prior ? b : a));
    kpis = `<div class="kpi" title="Valeur estimée par simulation, convertie en têtes (plus haut = mieux)"><dt>Bilan estimé</dt><dd>${signed(best.heads)}${HEAD}<small>± ${fmt(best.std_err)}</small></dd></div>`;
    if (net.card === best.card) {
      verdict = `<span class="verdict same"><i></i>Même choix que le réseau seul</span>`;
      kpis += `<div class="kpi"><dt>Gain vs réseau seul</dt><dd>${fmt(0)} <small>même carte</small></dd></div>`;
    } else {
      const z = best.gain_err > 0 ? best.gain / best.gain_err : 0;
      kpis += `<div class="kpi" title="Écart moyen avec la carte préférée du réseau (le ${net.card}), sur les mêmes simulations"><dt>Gain vs réseau seul (${net.card})</dt><dd>${signed(best.gain, 2)}${HEAD}<small>± ${fmt(best.gain_err, 2)}</small></dd></div>`;
      verdict =
        z >= 2
          ? `<span class="verdict net"><i></i>Avance nette sur le réseau</span>`
          : z >= 1
          ? `<span class="verdict prob"><i></i>Avance probable, à confirmer</span>`
          : `<span class="verdict noise"><i></i>Dans la marge d'erreur</span>`;
    }
    const lo = Math.min(...cards.map((c) => c.heads - c.std_err));
    const hi = Math.max(...cards.map((c) => c.heads + c.std_err));
    const span = hi - lo || 1;
    const pos = (x) => clamp(((x - lo) / span) * 88 + 8, 0, 100);
    list = cards
      .map(
        (c) =>
          `<div class="cand${c.card === s.best ? " best" : ""}${c.card === net.card ? " net" : ""}" data-card="${c.card}" title="${c.card} : ${signed(c.heads)} ± ${fmt(c.std_err)} têtes · réseau ${pct(c.prior)}"><span class="n" data-pen="${penOf(c.card)}">${c.card}</span><span class="track"><span class="fill" style="width:${pos(c.heads)}%"></span><span class="err" style="left:${pos(c.heads - c.std_err)}%;width:${pos(c.heads + c.std_err) - pos(c.heads - c.std_err)}%"></span></span><span class="v">${signed(c.heads)}</span><span class="p">${pct(c.prior)}</span></div>`
      )
      .join("");
    list = `<div class="cands"><div class="cands-head"><span>Cartes simulées</span><span>bilan · réseau</span></div>${list}</div>`;
    const objective = s.objective === "relative" ? "Bilan relatif aux adversaires, bonus de victoire compris." : "Bilan en têtes (négatif = têtes perdues).";
    foot = mine
      ? `Ton choix, le ${mine.card} : ${signed(mine.heads - best.heads)} tête(s) estimée(s) par rapport au conseil.`
      : selected !== null && selected !== s.best
      ? `Ton choix, le ${selected}, n'a pas été simulé : le réseau le juge peu prometteur.`
      : objective;
  } else if (s.kind === "policy") {
    const top = cards[0];
    kpis = `<div class="kpi"><dt>Confiance du réseau</dt><dd>${pct(top?.prior ?? 1)}</dd></div>`;
    list = `<div class="cands"><div class="cands-head"><span>Préférences du réseau</span><span></span></div>${cards
      .slice(0, 6)
      .map(
        (c) =>
          `<div class="cand${c.card === s.best ? " best" : ""}" data-card="${c.card}"><span class="n" data-pen="${penOf(c.card)}">${c.card}</span><span class="track"><span class="fill" style="width:${c.prior * 100}%"></span></span><span class="v">${pct(c.prior)}</span><span class="p"></span></div>`
      )
      .join("")}</div>`;
    foot = "Réseau seul : pas de simulation, donc pas d'estimation en têtes.";
  } else {
    foot = "Conseil d'une règle heuristique simple.";
  }
  return `<div class="adv-main"><span data-big="${s.best}"></span><div><p class="adv-say">Joue le <b>${s.best}</b></p>${verdict}</div></div>${kpis ? `<dl class="kpis">${kpis}</dl>` : ""}${list}<p class="adv-foot">${foot}</p>`;
}

// --- Scores et journal -------------------------------------------------------------------------
function scoreParts() {
  if (anim) return { base: anim.base, rp: anim.rp };
  const over = isOver();
  return { base: S.scores.map((s, p) => (over ? s - S.round_penalties[p] : s)), rp: S.round_penalties };
}

function renderScores() {
  const { base, rp } = scoreParts();
  const tot = base.map((b, p) => b + rp[p]);
  const min = Math.min(...tot);
  const lead = tot.some((t) => t !== min);
  const T = S.target_score;
  $("score-note").textContent = `fin à ${T}`;
  $("scores").innerHTML = tot
    .map(
      (t, p) => `<div class="score${p === 0 ? " me" : ""}${t >= 0.8 * T ? " danger" : ""}" data-score="${p}">
        ${avatar(p)}<span class="nm">${esc(nameOf(p))}${lead && t === min ? '<span class="lead">en tête</span>' : ""}</span>
        <span class="pts">${t}<small class="${rp[p] ? "" : "zero"}">${rp[p] ? `+${rp[p]} cette manche` : "0 cette manche"}</small></span>
        <span class="gauge" title="${t} / ${T}"><span class="base" style="width:${Math.min(100, (base[p] / T) * 100)}%"></span><span class="round" style="width:${Math.min(100 - Math.min(100, (base[p] / T) * 100), (rp[p] / T) * 100)}%"></span></span>
      </div>`
    )
    .join("");
}

function renderJournal() {
  const hist = anim ? S.history.slice(0, -1) : S.history;
  if (!hist.length) {
    $("journal").innerHTML = '<li><span></span><span class="empty">Rien encore : les tours joués s\'afficheront ici.</span></li>';
    return;
  }
  $("journal").innerHTML = hist
    .slice()
    .reverse()
    .map((h) => {
      const cards = Object.values(h.cards);
      const plays = Object.entries(h.cards)
        .map(([p, c]) => `<span class="pl${+p === 0 ? " me" : ""}" title="${esc(nameOf(+p))}"><b data-pen="${penOf(c)}">${c}</b>${esc(nameOf(+p))}</span>`)
        .join("");
      const took = S.taken
        .filter((t) => cards.includes(t.card))
        .map((t) => `<span class="took">${esc(nameOf(t.player))} ramasse R${t.row + 1} : +${t.penalty}${HEAD}${t.reason === "sixth" ? " (6e carte)" : " (carte trop basse)"}</span>`)
        .join("");
      return `<li><span class="t">T${h.turn}</span><span class="plays">${plays}</span>${took}</li>`;
    })
    .join("");
}

function winnersText() {
  const min = Math.min(...S.scores);
  const w = S.scores.map((s, p) => (s === min ? p : -1)).filter((p) => p >= 0);
  if (w.length === 1 && w[0] === 0) return "Tu gagnes la partie !";
  return `${w.map(nameOf).join(" et ")} ${w.length > 1 ? "gagnent" : "gagne"} la partie`;
}

// --- Animation de pose -----------------------------------------------------------------------
function targetRow(rows, c) {
  let best = null;
  let bestLast = 0;
  rows.forEach((r, i) => {
    const last = r.at(-1);
    if (last < c && last > bestLast) {
      best = i;
      bestLast = last;
    }
  });
  return best;
}

async function flyCard(c, fromEl, toEl, { duration = 520, fade = false, arc = 46 } = {}) {
  const a = box(fromEl);
  const b = box(toEl);
  fromEl.style.visibility = "hidden";
  if (motion.matches || !a.width) return;
  const ghost = cardEl(c);
  ghost.style.cssText = `left:${a.left}px;top:${a.top}px;--card-w:${a.width}px;--card-h:${a.height}px`;
  $("fx").appendChild(ghost);
  const dx = b.left + b.width / 2 - (a.left + a.width / 2);
  const dy = b.top + b.height / 2 - (a.top + a.height / 2);
  const s = fade ? 0.4 : b.width / a.width;
  await ghost.animate(
    [
      { transform: "translate(0, 0) scale(1) rotate(0deg)", opacity: 1 },
      { transform: `translate(${dx * 0.5}px, ${dy * 0.5 - arc}px) scale(${((1 + s) / 2) * 1.1}) rotate(${dx > 0 ? 8 : -8}deg)`, opacity: 1, offset: 0.5 },
      { transform: `translate(${dx}px, ${dy}px) scale(${s}) rotate(0deg)`, opacity: fade ? 0 : 1 },
    ],
    { duration, easing: "cubic-bezier(.45,.05,.3,1)", fill: "forwards" }
  ).finished;
  ghost.remove();
}

async function flip(item, c) {
  const back = item.querySelector(".card");
  if (!motion.matches) await back.animate([{ transform: "scaleX(1)" }, { transform: "scaleX(0)" }], { duration: 130, easing: "ease-in" }).finished;
  const face = cardEl(c);
  back.replaceWith(face);
  if (!motion.matches) await face.animate([{ transform: "scaleX(0)" }, { transform: "scaleX(1)" }], { duration: 170, easing: "ease-out" }).finished;
}

function floatPen(p, pen) {
  const anchor = document.querySelector(`[data-score="${p}"] .pts`);
  if (!anchor) return;
  const r = box(anchor);
  const f = document.createElement("span");
  f.className = "float-pen";
  f.textContent = `+${pen}`;
  f.style.left = `${r.left - 14}px`;
  f.style.top = `${r.top - 6}px`;
  document.body.appendChild(f);
  setTimeout(() => f.remove(), 1300);
  const row = document.querySelector(`[data-score="${p}"]`);
  row.classList.remove("bump");
  void row.offsetWidth;
  row.classList.add("bump");
}

function rowCards(r) {
  return $("board").querySelector(`.row[data-row="${r}"] .row-cards`);
}

async function placeCard(r, c, item) {
  const slot = rowCards(r).children[anim.rows[r].length];
  const src = item?.querySelector(".card");
  if (src && slot) await flyCard(c, src, slot);
  anim.rows[r].push(c);
  renderBoard();
  rowCards(r).children[anim.rows[r].length - 1]?.classList.add("land");
  if (item) {
    item.classList.remove("next");
    item.classList.add("done");
    if (src) src.style.visibility = "";
  }
}

async function takeRow(p, r, c, item) {
  const rowEl = $("board").querySelector(`.row[data-row="${r}"]`);
  rowEl.classList.add("flash");
  await wait(320);
  const pen = rowPenalty(anim.rows[r]);
  const target = document.querySelector(`[data-score="${p}"] .avatar`) || rowEl;
  const cards = [...rowEl.querySelectorAll(".row-cards .card:not(.slot)")];
  await Promise.all(cards.map((el, k) => wait(k * 70).then(() => flyCard(+el.dataset.card, el, target, { duration: 620, fade: true, arc: 80 }))));
  anim.rp[p] += pen;
  anim.rows[r] = [];
  renderBoard();
  renderScores();
  floatPen(p, pen);
  await wait(200);
  await placeCard(r, c, item);
}

function buildStrip(plays, faceUp) {
  const strip = $("strip");
  strip.className = "strip";
  strip.innerHTML = "";
  $("strip-label").textContent = "Cartes du tour";
  const nodes = new Map();
  for (const { p, c } of plays) {
    const it = stripItem(p, faceUp ? cardEl(c) : cardBackEl());
    nodes.set(c, it);
    strip.appendChild(it);
  }
  return nodes;
}

async function animateTurn(before, plays, base, rp) {
  anim = { rows: before, queue: [...plays].sort((a, b) => a.c - b.c), base, rp, nodes: null, waiting: false, turn: S.history.length ? S.history.at(-1).turn : 1 };
  render();
  const nodes = buildStrip(plays, false);
  anim.nodes = nodes;
  if (narrow()) $("table").scrollIntoView({ behavior: motion.matches ? "auto" : "smooth", block: "nearest" });
  await wait(260);
  await Promise.all(plays.map(({ c }, i) => wait(i * 90).then(() => flip(nodes.get(c), c))));
  await wait(380);
  // Tri croissant (ordre de résolution), animé par FLIP.
  const first = new Map([...nodes].map(([c, n]) => [c, box(n)]));
  for (const { c } of anim.queue) $("strip").appendChild(nodes.get(c));
  if (!motion.matches) {
    for (const [c, n] of nodes) {
      const a = first.get(c);
      const b = box(n);
      n.animate([{ transform: `translate(${a.left - b.left}px, ${a.top - b.top}px)` }, { transform: "none" }], { duration: 420, easing: "cubic-bezier(.2,.8,.25,1)" });
    }
  }
  await wait(520);
  await runQueue();
}

async function runQueue() {
  while (anim.queue.length) {
    const { p, c } = anim.queue[0];
    const item = anim.nodes?.get(c);
    item?.classList.add("next");
    const r = targetRow(anim.rows, c);
    if (r === null) {
      if (S.phase !== "choose_row") break; // désaccord avec le serveur : on s'en remet à son état
      anim.waiting = true;
      busy = false;
      render();
      if (needsSuggestion()) prefetchSuggestion();
      if (narrow()) $("table").scrollIntoView({ behavior: motion.matches ? "auto" : "smooth", block: "nearest" });
      return;
    }
    if (anim.rows[r].length >= ROW_LIMIT) await takeRow(p, r, c, item);
    else await placeCard(r, c, item);
    anim.queue.shift();
    await wait(120);
  }
  await wait(300);
  anim = null;
  busy = false;
  render();
  if (isOver()) setTimeout(() => openStats({ auto: true, celebrate: true }), motion.matches ? 0 : 650);
  else if (S.phase === "choose_cards") {
    prefetchSuggestion();
    $("opponents").querySelector("input")?.focus({ preventScroll: true });
  }
}

/** Rechargement de la page pendant un choix de rangée : on reconstitue la file du tour. */
function resumePending() {
  const last = S.history.at(-1);
  const plays = last ? sortedPlays(last.cards) : [{ p: S.pending.player, c: S.pending.card }];
  const { base, rp } = scoreParts();
  anim = { rows: S.rows.map((r) => [...r]), queue: plays.filter((x) => x.c >= S.pending.card), base: [...base], rp: [...rp], nodes: null, waiting: true, turn: S.turn + 1 };
  anim.nodes = buildStrip(plays, true);
  for (const { c } of plays) if (c < S.pending.card) anim.nodes.get(c).classList.add("done");
  anim.nodes.get(S.pending.card)?.classList.add("next");
}

// --- 3. Jeu : actions ----------------------------------------------------------------------
async function submitTurn() {
  if (busy || anim) return;
  const err = (m, el) => {
    $("turn-error").textContent = m;
    el?.focus();
  };
  if (selected === null || !S.hand.includes(selected)) return err("Touche d'abord la carte que tu poses.");
  const bad = validateOpps();
  if (bad) {
    const p = +bad.dataset.p;
    const why = bad.dataset.why;
    bad.classList.remove("shake");
    void bad.offsetWidth;
    bad.classList.add("shake");
    return err(why ? `Carte de ${nameOf(p)} : ${why}.` : `Il manque la carte de ${nameOf(p)}.`, bad.querySelector(".seat"));
  }
  const others = {};
  const plays = [{ p: 0, c: selected }];
  for (const b of $("opponents").querySelectorAll(".opp")) {
    const c = parseCards(b.querySelector("input").value)[0];
    others[b.dataset.p] = c;
    plays.push({ p: +b.dataset.p, c });
  }
  busy = true;
  $("submit-turn").disabled = true;
  const before = S.rows.map((r) => [...r]);
  const base = [...S.scores];
  const rp = [...S.round_penalties];
  const body = { my_card: selected, others, ...adviceFor(selected) };
  try {
    S = await api(`/api/assist/${S.id}/turn`, body);
  } catch (e) {
    busy = false;
    $("submit-turn").disabled = false;
    return err(e.message);
  }
  $("submit-turn").disabled = false;
  $("turn-error").textContent = "";
  meta.log.push({ t: "turn", body });
  saveMeta();
  selected = null;
  suggestion = null;
  if (S.phase === "choose_cards") prefetchSuggestion();
  await animateTurn(before, plays, base, rp);
}

/** Conseil affiché au moment de jouer (gardé dans le journal : il sert au bilan, même après une correction). */
function adviceFor(card) {
  const sug = suggestion?.decision === "card" && sugKeyLoaded === sugKey() ? suggestion : null;
  if (!sug) return {};
  const out = { advised: sug.best };
  if (sug.kind === "search" && card !== sug.best) {
    const mine = sug.cards.find((x) => x.card === card);
    const best = sug.cards.find((x) => x.card === sug.best);
    if (mine && best) out.gap = Math.round((mine.heads - best.heads) * 100) / 100;
  }
  return out;
}

async function chooseRow(r) {
  if (busy || !waitingChoice()) return;
  busy = true;
  anim.waiting = false;
  render();
  try {
    S = await api(`/api/assist/${S.id}/row`, { row: r });
  } catch (e) {
    busy = false;
    anim.waiting = true;
    render();
    return toast(e.message);
  }
  meta.log.push({ t: "row", body: { row: r } });
  saveMeta();
  if (S.phase === "choose_cards") prefetchSuggestion();
  const { p, c } = anim.queue[0];
  await takeRow(p, r, c, anim.nodes?.get(c));
  anim.queue.shift();
  await runQueue();
}

/** Rejoue toutes les saisies dans une session neuve (corriger une erreur, ou serveur redémarré). */
async function replay(log) {
  const config = meta.config || { n_players: S.n_players, mode: S.mode, target_score: S.target_score, advisor: S.advisor };
  let st = await api("/api/assist", config);
  for (const a of log) st = await api(`/api/assist/${st.id}/${a.t}`, a.body);
  return st;
}

async function undo() {
  if (busy || anim?.waiting === false) return;
  const last = meta.log.at(-1);
  if (!last) return;
  if (last.t === "round") {
    if (isOver() || S.phase === "setup") return;
    return goDeal(last.body); // aucun tour joué : on corrige directement la donne
  }
  busy = true;
  toast("Retour en arrière…");
  try {
    const oldId = S.id;
    const log = meta.log.slice(0, -1);
    const st = await replay(log);
    store.del(`souffleur:${oldId}`);
    S = st;
    meta.log = log;
    meta.config = meta.config || { n_players: S.n_players, mode: S.mode, target_score: S.target_score, advisor: S.advisor };
    saveMeta();
    setUrl(S.id);
    anim = null;
    suggestion = null;
    sugPromiseKey = null;
    oppKey = null;
    if (last.t === "turn") {
      selected = last.body.my_card;
      oppPrefill = last.body.others;
    }
    busy = false;
    goPlay();
    toast(last.t === "turn" ? "Tour annulé : corrige la saisie puis révèle à nouveau." : "Choix de rangée annulé.");
  } catch (e) {
    busy = false;
    toast(`Impossible d'annuler : ${e.message}`);
  }
}

// --- Bilan : manche et partie, joueur par joueur -------------------------------------------------
let statsTab = null; // onglet affiché : "game" ou numéro de manche
let statsData = null;

async function openStats({ auto = false, celebrate = false } = {}) {
  if (!S) return;
  try {
    statsData = await api(`/api/assist/${S.id}/stats`);
  } catch (e) {
    // « Not Found » (et non « Session introuvable ») : le serveur lancé ne connaît pas encore cette route.
    return toast(e.message === "Not Found" ? "Bilan indisponible : le serveur date d'avant cette version, relance « python -m server »." : `Bilan indisponible : ${e.message}`, 6000);
  }
  const rounds = statsData.rounds;
  const over = S.phase === "game_over";
  if (auto || statsTab === null || (statsTab !== "game" && !rounds.some((r) => r.round === statsTab))) {
    statsTab = over || !rounds.length ? "game" : rounds.at(-1).round;
  }
  closePick();
  show("stats");
  renderStatsScreen();
  if (celebrate && over && S.scores[0] === Math.min(...S.scores)) confetti();
}

function renderStatsScreen() {
  const st = statsData;
  const over = S.phase === "game_over";
  const roundOver = S.phase === "round_over";
  const cur = st.rounds.at(-1);
  let eyebrow, title, sub;
  if (over) {
    eyebrow = "Partie terminée";
    const order = S.scores.map((s, p) => ({ p, s })).sort((a, b) => a.s - b.s);
    const loser = order.at(-1);
    title = S.scores[0] === order[0].s && order.filter((o) => o.s === order[0].s).length === 1 ? "Victoire !" : winnersText() + ".";
    sub = `${S.scores[0] === order[0].s ? winnersText() + " · " : ""}${nameOf(loser.p)} a atteint ${loser.s} têtes (fin à ${S.target_score}), en ${st.game.rounds_played} manche${st.game.rounds_played > 1 ? "s" : ""}.`;
  } else if (roundOver) {
    eyebrow = `Manche ${S.round} terminée`;
    const r = cur.players;
    const best = Math.min(...r.map((x) => x.heads));
    const winners = r.filter((x) => x.heads === best).map((x) => nameOf(x.player));
    title = `${winners.join(" et ")} ${winners.length > 1 ? "remportent" : "remporte"} la manche`;
    sub = `Personne n'a atteint ${S.target_score} têtes : on redistribue pour la manche ${S.round + 1}.`;
  } else {
    eyebrow = "Bilan en direct";
    title = cur ? `Manche ${cur.round}, tour ${Math.min(S.turn + 1, HAND)}` : "Pas encore de tour joué";
    sub = "Les chiffres de la manche en cours s'arrêtent au dernier tour révélé.";
  }
  $("st-eyebrow").textContent = eyebrow;
  $("st-title").textContent = title;
  $("st-sub").textContent = sub;
  $("st-next").hidden = !(over || roundOver);
  $("st-next").textContent = over ? "Nouvelle partie →" : "Donne suivante →";
  $("st-back").textContent = S.phase === "setup" ? "Retour à la donne" : "Retour au plateau";

  const tabs = [{ id: "game", label: over ? "La partie" : "Partie en cours" }, ...st.rounds.map((r) => ({ id: r.round, label: `Manche ${r.round}${r.done ? "" : " · en cours"}` }))];
  $("st-tabs").innerHTML = tabs
    .map((t) => `<button type="button" role="tab" data-tab="${t.id}" aria-selected="${t.id === statsTab}">${esc(t.label)}</button>`)
    .join("");
  $("st-tabs").querySelectorAll("[data-tab]").forEach((b) =>
    b.addEventListener("click", () => {
      statsTab = b.dataset.tab === "game" ? "game" : +b.dataset.tab;
      renderStatsScreen();
    })
  );
  renderStats($("st-body"), st, statsTab, { nameOf, colorOf, avatar, esc, head: HEAD, me: 0 });
}

function confetti() {
  if (motion.matches) return;
  const box = document.createElement("div");
  box.className = "confetti";
  const colors = ["#6a3fb5", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"];
  for (let i = 0; i < 90; i++) {
    const c = document.createElement("i");
    c.style.left = `${Math.random() * 100}%`;
    c.style.background = colors[i % colors.length];
    c.style.animationDuration = `${1.8 + Math.random() * 1.8}s`;
    c.style.animationDelay = `${Math.random() * 0.6}s`;
    box.appendChild(c);
  }
  document.body.appendChild(box);
  setTimeout(() => box.remove(), 4500);
}

function nextStep() {
  if (S.phase === "game_over") {
    store.del("souffleur:last");
    setUrl(null);
    S = null;
    $("resume").hidden = true;
    renderSetup();
    show("setup");
  } else goDeal();
}

// --- Démarrage --------------------------------------------------------------------------------
async function resume(id) {
  meta = store.get(`souffleur:${id}`, null) || { names: [], log: [], config: null };
  try {
    S = await api(`/api/assist/${id}`);
  } catch (e) {
    if (e.status !== 404 || !meta.log?.length || !meta.config) {
      setUrl(null);
      store.del("souffleur:last");
      return false;
    }
    // Le serveur a redémarré : on reconstruit la partie à partir du journal.
    S = await replay(meta.log);
    store.del(`souffleur:${id}`);
    saveMeta();
    setUrl(S.id);
    toast("Partie restaurée à partir du journal.");
  }
  setUrl(S.id);
  if (S.phase === "setup") goDeal();
  else {
    goPlay();
    if (isOver()) openStats({ auto: true });
  }
  return true;
}

async function init() {
  // Configuration
  document.querySelectorAll(".stepper button").forEach((b) =>
    b.addEventListener("click", () => {
      const inp = $(b.dataset.target);
      inp.value = clamp((Math.round(+inp.value) || 0) + +b.dataset.step, +inp.min || 1, +inp.max || 999);
      inp.dispatchEvent(new Event("input"));
    })
  );
  $("players").addEventListener("input", renderSetup);
  $("players").addEventListener("change", () => ($("players").value = playersValue()));
  document.querySelectorAll("#mode button").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll("#mode button").forEach((x) => x.setAttribute("aria-checked", x === b));
      renderDeck();
    })
  );
  // Survoler une ligne de la légende met en avant les cartes concernées dans la grille.
  const legend = $("deck-legend");
  for (const [on, off] of [["pointerover", "pointerout"], ["focusin", "focusout"]]) {
    legend.addEventListener(on, (e) => focusPen(e.target.closest("[data-pen]")?.dataset.pen));
    legend.addEventListener(off, () => focusPen(null));
  }
  $("start").addEventListener("click", startGame);
  new ResizeObserver(() => layout()).observe($("col-main"));
  new ResizeObserver(() => placeSeats()).observe($("as-ring"));
  addEventListener("resize", () => {
    layout();
    placePick();
    // La course aux têtes se dessine à la taille de sa case.
    if (statsData && !$("screen-stats").hidden) renderStatsScreen();
  });
  $("pick").addEventListener("keydown", pickKeydown);
  document.addEventListener("pointerdown", (e) => {
    if (pick && !e.target.closest("#pick, .opp")) closePick();
  });

  // Donne
  document.querySelectorAll(".tray").forEach((t) => {
    t.addEventListener("click", () => setActive(t.dataset.tray));
    t.addEventListener("keydown", (e) => e.target === t && (e.key === "Enter" || e.key === " ") && (e.preventDefault(), setActive(t.dataset.tray)));
  });
  for (const k of ["hand", "rows"]) {
    $(`quick-${k}`).addEventListener("focus", () => setActive(k));
    $(`quick-${k}`).addEventListener("input", () => readQuick(k));
    $(`quick-${k}`).addEventListener("blur", () => syncQuick(k));
  }
  $("in-turn").addEventListener("input", renderDeal);
  $("join").addEventListener("toggle", renderDeal);
  $("start-round").addEventListener("click", startRound);
  $("back-to-play").addEventListener("click", goPlay);

  // Jeu
  $("submit-turn").addEventListener("click", submitTurn);
  $("undo").addEventListener("click", undo);
  $("undo-2").addEventListener("click", undo);
  $("next-round").addEventListener("click", nextStep);
  $("show-summary").addEventListener("click", () => openStats({ auto: true }));
  $("live-stats").addEventListener("click", () => openStats());
  $("st-back").addEventListener("click", () => (S.phase === "setup" ? goDeal() : goPlay()));
  $("st-next").addEventListener("click", nextStep);
  $("redeal").addEventListener("click", () => {
    const last = [...meta.log].reverse().find((a) => a.t === "round");
    goDeal(last?.body || null);
  });

  let agents = [];
  try {
    ({ agents } = await api("/api/agents"));
  } catch (e) {
    toast(`Serveur injoignable : ${e.message}`);
  }
  const groups = {};
  for (const a of agents) (groups[advisorInfo(a).group] ||= []).push(a);
  $("advisor").innerHTML = Object.entries(groups)
    .map(([g, list]) => `<optgroup label="${esc(g)}">${list.map((a) => `<option value="${esc(a)}">${esc(advisorInfo(a).label)}</option>`).join("")}</optgroup>`)
    .join("");
  // Par défaut : la simulation sur long-v1, première du classement Elo dans les deux paquets (nettement en réduit).
  $("advisor").value = agents.find((a) => a.startsWith("search:") && a.includes("/long-v1/")) || agents.find((a) => a.startsWith("search:")) || agents[0] || "";
  const help = () => ($("advisor-help").textContent = $("advisor").value ? advisorInfo($("advisor").value).help : "");
  $("advisor").addEventListener("change", help);
  help();
  renderSetup();

  const id = new URLSearchParams(location.search).get("session");
  if (id && (await resume(id))) return;
  show("setup");
  const lastId = store.get("souffleur:last", null);
  if (lastId && lastId !== id) {
    $("resume").hidden = false;
    $("resume").onclick = async () => {
      if (!(await resume(lastId))) {
        $("resume").hidden = true;
        toast("Cette partie n'existe plus.");
      }
    };
  }
}

init();
