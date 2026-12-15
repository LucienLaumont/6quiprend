// Tirage · jouer contre l'IA. Le serveur (server/app.py) tient la partie ; cette page compose la table
// (un bot par siège), anime chaque tour à partir des événements renvoyés et affiche le bilan (assistant-stats.js).

import { rowPenalty } from "/static/cards.js";
import { HEAD_PATH, cardBack, tcard } from "/static/tirage.js";
import { renderStats } from "/static/assistant-stats.js";

/** Carte Tirage dont la taille suit --card-w (fixée par le plateau, la main, les sièges…). */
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
const ROW_LIMIT = 5;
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
};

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

// --- Les bots ------------------------------------------------------------------------------
// Cinq niveaux, du hasard au réseau qui simule. Les chiffres viennent du journal d'expériences
// (4 joueurs, paquet réduit ; le hasard pur y gagnerait 25 %).
const GLYPHS = {
  random: "M5 5h14v14H5z M9 9h.01 M15 15h.01 M12 12h.01 M15 9h.01 M9 15h.01",
  smallest_gap: "M6 4v16 M18 4v16 M9 12h6 M11 10l-2 2l2 2 M13 10l2 2l-2 2",
  counting: "M5 6v12 M9 6v12 M13 6v12 M17 6v12 M3 16L21 8",
  rl: "M5 6l7 6l7-6 M5 18l7-6l7 6 M5 6v12 M19 6v12",
  search: "M12 21v-6 M12 15L6 9 M12 15l6-6 M6 9V4 M6 9L3 6 M18 9V4 M18 9l3-3",
};
const STAT_NOTE = "4 joueurs, paquet réduit · le hasard gagnerait 25 %";
const MAIN_MODEL = "long-v1"; // réseau du Réseau et du Stratège (meilleur modèle validé, journal du 16/12)
let ROSTER = []; // bots proposés : { spec, lv, name, short, desc, stat, speed, glyph, exp }
const modelOf = (spec) => spec.split("?")[0].split("/").slice(-2, -1)[0] || spec;
const kindOf = (spec) => (spec.startsWith("search:") ? "search" : spec.startsWith("rl:") ? "rl" : spec);

// Classement Elo (python -m evaluation.ladder, tables de 4 mélangées, le Compteur fixé à 1000) : quand il couvre
// les cinq bots principaux, il donne leurs niveaux, dans le paquet choisi ; sinon, les niveaux fixes ci-dessous.
let LADDER = null;
const MODE_NAME = { reduced: "paquet réduit", full: "104 cartes" };
// Même joueur, quelle que soit la machine : type, dossier du modèle, fichier et réglages (sans le périphérique)
function specKey(spec) {
  const [head, query = ""] = String(spec).split("?");
  const kind = kindOf(head);
  if (kind !== "rl" && kind !== "search") return head;
  const q = new URLSearchParams(query);
  q.delete("device");
  q.sort();
  return `${kind}:${head.slice(kind.length + 1).replaceAll("\\", "/").split("/").slice(-2).join("/")}?${q}`;
}
function eloOf(spec, mode) {
  if (!LADDER) return null;
  const name = Object.keys(LADDER.players || {}).find((n) => specKey(LADDER.players[n]) === specKey(spec));
  const board = LADDER.boards?.find((b) => b.mode === mode && b.n_players === 4);
  return (name && board?.ratings.find((r) => r.name === name)) || null;
}
function applyElo() {
  for (const b of ROSTER) {
    b.elo = eloOf(b.spec, setup.mode);
    if (b.lv0 === undefined) b.lv0 = b.lv;
    b.lv = b.lv0;
  }
  const main = ROSTER.filter((b) => !b.exp);
  if (main.length && main.every((b) => b.elo)) [...main].sort((x, y) => x.elo.rating - y.elo.rating).forEach((b, i) => (b.lv = i + 1));
  ROSTER.sort((x, y) => (x.exp ? 1 : 0) - (y.exp ? 1 : 0) || (x.exp ? (y.elo?.rating ?? -1e9) - (x.elo?.rating ?? -1e9) : x.lv - y.lv));
}
const eloText = (b) => `Elo ${Math.round(b.elo.rating)}`;
const eloNote = (b) =>
  `Classement Elo, ${MODE_NAME[setup.mode] || setup.mode}, tables de 4 mélangées · le Compteur vaut 1000 · intervalle à 95 % : ${Math.round(b.elo.low)} – ${Math.round(b.elo.high)}`;

function buildRoster(agents) {
  const rl = agents.filter((a) => a.startsWith("rl:"));
  const search = agents.filter((a) => a.startsWith("search:"));
  const mainRl = rl.find((a) => a.includes(`/${MAIN_MODEL}/`)) || rl[0];
  const mainSearch = search.find((a) => a.includes(`/${MAIN_MODEL}/`)) || search[0];
  const ref = (spec) => spec?.includes(`/${MAIN_MODEL}/`);
  const list = [];
  if (agents.includes("random")) list.push({ spec: "random", lv: 1, name: "Le Hasard", short: "Hasard", desc: "Joue une carte au hasard.", speed: "instantané" });
  if (agents.includes("smallest_gap"))
    list.push({ spec: "smallest_gap", lv: 2, name: "L'Écart", short: "Écart", desc: "Pose là où l'écart est le plus petit.", speed: "instantané" });
  if (agents.includes("counting"))
    list.push({ spec: "counting", lv: 3, name: "Le Compteur", short: "Compteur", desc: "Compte les cartes vues, fuit la 6e place.", speed: "instantané", stat: "36 % contre 3 Écarts" });
  if (mainRl)
    list.push({ spec: mainRl, lv: 4, name: "Le Réseau", short: "Réseau", desc: "Entraîné en jouant contre lui-même.", speed: "rapide", stat: ref(mainRl) ? "56 % contre 3 Compteurs" : null });
  if (mainSearch)
    list.push({ spec: mainSearch, lv: 5, name: "Le Stratège", short: "Stratège", desc: "Le Réseau, qui simule 32 suites avant chaque coup.", speed: "≈ 0,5 s / coup", stat: ref(mainSearch) ? "58 % contre 3 Compteurs" : null });
  for (const spec of [...rl, ...search]) {
    if (spec === mainRl || spec === mainSearch) continue;
    const m = modelOf(spec);
    const s = spec.startsWith("search:");
    list.push({ spec, lv: 0, exp: true, name: `${m} · ${s ? "simulation" : "réseau"}`, short: m, desc: s ? "Modèle expérimental, avec simulation." : "Modèle expérimental, réseau seul.", speed: s ? "≈ 0,5 s / coup" : "rapide" });
  }
  for (const b of list) b.glyph = GLYPHS[kindOf(b.spec)] || GLYPHS.random;
  return list;
}
const botOf = (spec) => ROSTER.find((b) => b.spec === spec) || { spec, lv: 0, exp: true, name: modelOf(spec), short: modelOf(spec), desc: "", speed: "", glyph: GLYPHS[kindOf(spec)] || GLYPHS.random };
const lvStyle = (b) => (b.lv ? `--lv:var(--heat-${b.lv - 1});${b.lv >= 4 ? "--lv-ink:#170f20;" : ""}` : "");
const tile = (b, sm = false) => `<span class="bot${sm ? " sm" : ""}" style="${lvStyle(b)}" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="${b.glyph}"/></svg></span>`;
const pips = (b) => `<span class="pips${b.lv ? "" : " unrated"}" style="${lvStyle(b)}" title="${b.lv ? `Niveau ${b.lv} sur 5` : "Hors échelle"}">${[1, 2, 3, 4, 5].map((i) => `<i class="${i <= b.lv ? "on" : ""}"></i>`).join("")}</span>`;

// --- Placement des sièges autour de la table ------------------------------------------------
// Toi en bas au centre ; les k adversaires à égale distance les uns des autres sur le pourtour de la
// table, dans le sens des aiguilles d'une montre (le siège 1 est à ta gauche). L'écart étant constant
// et le départ au milieu du bas, la table est symétrique quel que soit le nombre de joueurs.
// Le plateau occupe ce qui reste : on ne réserve une bande (haut, côtés) que si un siège s'y trouve.
const GAP = 12;
const HUG = 18; // composer : écart entre la table et ses sièges
function placeSeats(ring) {
  const seats = [...ring.querySelectorAll(":scope > .tseat")];
  if (narrow() || !ring.offsetParent || !seats.length) {
    for (const v of ["--it", "--ib", "--is"]) ring.style.removeProperty(v);
    return;
  }
  const pad = parseFloat(getComputedStyle(ring).paddingLeft) || 0;
  const W = ring.clientWidth - 2 * pad;
  const H = ring.clientHeight - 2 * pad;
  const sw = Math.max(...seats.map((el) => el.offsetWidth));
  const sh = Math.max(...seats.map((el) => el.offsetHeight));
  // Jeu : les sièges longent le bord et le plateau prend le reste. Composer : une table compacte au
  // centre, les sièges à distance fixe autour d'elle.
  const hug = ring.classList.contains("setup-ring");
  let A = W / 2 - sw / 2; // demi-largeur et demi-hauteur du tracé des centres de sièges
  let B = H / 2 - sh / 2;
  if (hug) {
    // Table compacte ; on l'allonge juste assez pour que les sièges ne se touchent pas.
    const k = seats.length - 1;
    const tw = Math.max(280, Math.min(460, W - 2 * (sw + HUG)));
    const need = 2 * (((k + 1) * (sw + 14)) / 4 - tw / 2 - 2 * HUG - sw / 2 - sh / 2);
    const th = Math.max(240, Math.min(Math.max(300, need), H - 2 * (sh + HUG)));
    ring.style.setProperty("--cw", `${tw}px`);
    ring.style.setProperty("--ch", `${th}px`);
    A = tw / 2 + HUG + sw / 2;
    B = th / 2 + HUG + sh / 2;
  }
  const at = (d) => {
    // Point à la distance d du milieu du bas, en partant vers la gauche.
    if (d <= A) return [-d, B];
    if ((d -= A) <= 2 * B) return [-A, B - d];
    if ((d -= 2 * B) <= 2 * A) return [-A + d, -B];
    if ((d -= 2 * A) <= 2 * B) return [A, -B + d];
    return [A - (d - 2 * B), B];
  };
  const put = (el, [x, y]) => {
    el.style.setProperty("--x", `${pad + W / 2 + x}px`);
    el.style.setProperty("--y", `${pad + H / 2 + y}px`);
  };
  const others = seats.filter((el) => el.dataset.p !== "0").sort((a, b) => a.dataset.p - b.dataset.p);
  const perimeter = 4 * (A + B);
  let top = false;
  let side = false;
  others.forEach((el, i) => {
    const [x, y] = at((perimeter * (i + 1)) / (others.length + 1));
    if (Math.abs(y + B) < 1) top = true;
    if (Math.abs(Math.abs(x) - A) < 1) side = true;
    put(el, [x, y]);
  });
  const me = seats.find((el) => el.dataset.p === "0");
  if (me) put(me, [0, B]);
  ring.style.setProperty("--it", `${pad + (top ? sh + GAP : 0)}px`);
  ring.style.setProperty("--ib", `${pad + sh + GAP}px`);
  ring.style.setProperty("--is", `${pad + (side ? sw + GAP : 0)}px`);
}

/** Animation d'entrée, retirée à la fin pour ne jamais se rejouer. */
function enter(el, delay = 0) {
  if (motion.matches) return;
  el.style.animationDelay = `${delay}ms`;
  el.classList.add("enter");
  el.addEventListener("animationend", () => el.classList.remove("enter"), { once: true });
}

// --- Navigation -------------------------------------------------------------------------------
const SCREENS = ["setup", "play", "stats"];
function show(screen) {
  for (const s of SCREENS) $(`screen-${s}`).hidden = s !== screen;
  document.querySelectorAll("#steps li").forEach((li) => {
    li.classList.toggle("current", li.dataset.step === screen);
    li.classList.toggle("done", SCREENS.indexOf(li.dataset.step) < SCREENS.indexOf(screen));
  });
  document.body.classList.toggle("is-play", screen === "play");
  document.body.classList.toggle("is-setup", screen === "setup");
  window.scrollTo({ top: 0, behavior: "auto" });
  if (screen === "play") layout();
}
const narrow = () => viewW() <= 860;

// =================================================================================================
// 1. Composer la table
// =================================================================================================
let setup = store.get("jouer:setup", null) || { players: 4, seats: [], mode: "reduced", target: 66, advisor: null };
let openSeat = null; // siège dont la liste est ouverte
const saveSetup = () => store.set("jouer:setup", setup);
const specOk = (spec) => ROSTER.some((b) => b.spec === spec);
const byLevel = (lv) => ROSTER.find((b) => b.lv === lv)?.spec;

function fitSeats() {
  const k = setup.players - 1;
  const fallback = byLevel(3) || ROSTER[0]?.spec;
  setup.seats = setup.seats.filter(specOk);
  while (setup.seats.length < k) setup.seats.push(setup.seats.at(-1) || fallback);
  setup.seats.length = k;
}

const PRESETS = [
  { label: "Débutants", levels: [1, 2] },
  { label: "Mélange", levels: [2, 3, 4] },
  { label: "Costauds", levels: [4, 5] },
  { label: "Stratèges", levels: [5] },
];

function renderSetup() {
  fitSeats();
  $("players").value = setup.players;
  const ring = $("setup-ring");
  // On ne touche qu'aux sièges qui changent : ajout (entrée), retrait, ou bot remplacé (sa tuile seule).
  const k = setup.players - 1;
  const first = !ring.querySelector(".seat-b");
  ring.querySelectorAll(".seat-b").forEach((el) => +el.dataset.p > k && el.remove());
  for (let p = 1; p <= k; p++) {
    let el = ring.querySelector(`.seat-b[data-p="${p}"]`);
    const spec = setup.seats[p - 1];
    if (!el) {
      el = document.createElement("button");
      el.type = "button";
      el.className = "tseat seat-b";
      el.dataset.p = p;
      el.style.setProperty("--c", COLORS[p - 1]);
      el.setAttribute("aria-haspopup", "dialog");
      el.addEventListener("click", () => (openSeat === p ? closeRoster(true) : openRoster(p)));
      ring.appendChild(el);
      enter(el, first ? p * 30 : 0);
    } else if (el.dataset.spec !== spec && !motion.matches) {
      el.classList.remove("swap");
      void el.offsetWidth;
      el.classList.add("swap");
    }
    if (el.dataset.spec !== spec) {
      const b = botOf(spec);
      el.dataset.spec = spec;
      el.setAttribute("aria-label", `Siège ${p} : ${b.name}. Changer de bot`);
      el.innerHTML = `${tile(b)}<span class="s-txt"><span class="s-nm">${esc(b.name)}</span><span class="s-sub">Siège ${p}${pips(b)}</span></span>`;
    }
    el.setAttribute("aria-expanded", openSeat === p);
  }
  placeSeats(ring);
  renderSummary();
  ring.querySelector(".ring-hint").hidden = openSeat !== null;
  document.querySelectorAll("#mode button").forEach((x) => x.setAttribute("aria-checked", x.dataset.value === setup.mode));
  $("mode-reduced").textContent = `cartes 1–${10 * setup.players + 4}`;
  $("target").value = setup.target;
  if (openSeat !== null) renderRoster();
}

// Résumé au centre de la table : il ne se redessine que si ce qu'il montre a changé.
const LEVELS = ["Tranquille", "Abordable", "Relevée", "Coriace", "Redoutable"];
function renderSummary() {
  const bots = setup.seats.map(botOf);
  const mean = bots.reduce((a, b) => a + (b.lv || 4), 0) / bots.length; // modèle expérimental ≈ un Réseau
  const lv = clamp(Math.round(mean), 1, 5);
  const mix = [];
  for (const b of bots) {
    const m = mix.find((x) => x.b.spec === b.spec);
    if (m) m.n++;
    else mix.push({ b, n: 1 });
  }
  mix.sort((x, y) => (y.b.lv || 4) - (x.b.lv || 4));
  const deck = setup.mode === "reduced" ? 10 * setup.players + 4 : 104;
  const html = `<div class="ts-level"><p class="cap">Table</p><h2>${LEVELS[lv - 1]}</h2>
      <span class="ts-gauge" style="--lv:var(--heat-${lv - 1})" title="Niveau moyen ${fmt(mean)} sur 5">${[1, 2, 3, 4, 5].map((i) => `<i class="${i <= lv ? "on" : ""}"></i>`).join("")}</span></div>
    <div class="ts-mix">${mix.map(({ b, n }) => `<span>${tile(b, true)}${esc(b.short)}${n > 1 ? `<b>×${n}</b>` : ""}</span>`).join("")}</div>
    <dl class="ts-facts">
      <div><dt>Joueurs</dt><dd>${setup.players}</dd></div>
      <div><dt>Cartes</dt><dd>1–${deck}</dd></div>
      <div><dt>Fin</dt><dd>${setup.target}${HEAD}</dd></div>
      <div title="Chance de gagner en jouant au hasard"><dt>Au hasard</dt><dd>1/${setup.players}</dd></div>
    </dl>`;
  const el = $("table-summary");
  if (el.dataset.html !== html) {
    el.dataset.html = html;
    el.innerHTML = html;
  }
}

function rosterOpt(b, current) {
  return `<button type="button" class="ro-opt" role="menuitemradio" aria-checked="${b.spec === current}" data-spec="${esc(b.spec)}">
    ${tile(b)}<span class="ro-txt"><b>${esc(b.name)}</b><span class="ro-desc">${esc(b.desc)}</span>${b.elo ? `<span class="ro-stat" title="${esc(eloNote(b))}">${eloText(b)}</span>` : b.stat ? `<span class="ro-stat" title="${STAT_NOTE}">${esc(b.stat)}</span>` : ""}</span>
    <span class="ro-side">${pips(b)}<span>${esc(b.speed)}</span></span></button>`;
}

function renderRoster() {
  const el = $("roster");
  const p = openSeat;
  const current = setup.seats[p - 1];
  const main = ROSTER.filter((b) => !b.exp);
  const exp = ROSTER.filter((b) => b.exp);
  const expOpen = exp.some((b) => b.spec === current);
  el.innerHTML = `<div class="ro-head" style="--c:${COLORS[p - 1]}"><i></i><span>Qui s'assoit au <b>siège ${p}</b> ?</span><button class="ro-x" type="button" aria-label="Fermer" data-close>×</button></div>
    <div role="menu">${main.map((b) => rosterOpt(b, current)).join("")}
    ${exp.length ? `<details class="ro-exp"${expOpen ? " open" : ""}><summary>Modèles expérimentaux (${exp.length})</summary>${exp.map((b) => rosterOpt(b, current)).join("")}</details>` : ""}</div>
    <div class="ro-foot"><button class="link-btn" type="button" data-all>Mettre ${esc(botOf(current).short)} à tous les sièges</button></div>`;
  el.setAttribute("aria-label", `Bot du siège ${p}`);
  el.querySelectorAll("[data-spec]").forEach((b) =>
    b.addEventListener("click", () => {
      setup.seats[p - 1] = b.dataset.spec;
      saveSetup();
      closeRoster(true);
    })
  );
  el.querySelector("[data-close]").addEventListener("click", () => closeRoster(true));
  el.querySelector("[data-all]").addEventListener("click", () => {
    setup.seats = setup.seats.map(() => current);
    saveSetup();
    closeRoster(true);
  });
}

function openRoster(p) {
  openSeat = p;
  $("roster").hidden = false;
  renderSetup();
  ($("roster").querySelector('[aria-checked="true"]') || $("roster").querySelector(".ro-opt"))?.focus({ preventScroll: true });
}

function closeRoster(refocus = false) {
  if (openSeat === null) return;
  const p = openSeat;
  openSeat = null;
  $("roster").hidden = true;
  renderSetup();
  if (refocus) $("setup-ring").querySelector(`.seat-b[data-p="${p}"]`)?.focus({ preventScroll: true });
}

function rosterKeys(e) {
  if (e.key === "Escape") return closeRoster(true);
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  const opts = [...$("roster").querySelectorAll(".ro-opt")].filter((o) => o.offsetParent);
  const i = opts.indexOf(document.activeElement);
  opts[(i + (e.key === "ArrowDown" ? 1 : -1) + opts.length) % opts.length]?.focus();
  e.preventDefault();
}

function applyPreset(levels) {
  const specs = levels.map(byLevel).filter(Boolean);
  if (!specs.length) return toast("Ces bots ne sont pas disponibles sur ce serveur.");
  setup.seats = setup.seats.map((_, i) => specs[i % specs.length]);
  saveSetup();
  closeRoster();
  renderSetup();
}

function renderAdvisorSelect() {
  const opts = ROSTER.filter((b) => b.lv >= 3 || b.exp);
  $("advisor").innerHTML =
    `<option value="">Sans conseil</option>` +
    opts.map((b) => `<option value="${esc(b.spec)}">${esc(b.lv ? `${b.name}${b.lv === 5 ? " (le plus fiable)" : ""}` : b.name)}</option>`).join("");
  const keep = setup.advisor === "" || opts.some((b) => b.spec === setup.advisor);
  $("advisor").value = keep ? setup.advisor : byLevel(5) || byLevel(4) || byLevel(3) || "";
  setup.advisor = $("advisor").value;
}

async function startGame() {
  $("setup-error").textContent = "";
  fitSeats();
  if (!ROSTER.length) return ($("setup-error").textContent = "Aucun bot disponible : le serveur est-il lancé ?");
  saveSetup();
  const advisor = setup.advisor || "";
  $("start").disabled = true;
  try {
    S = await api("/api/games", { n_players: setup.players, mode: setup.mode, target_score: setup.target, opponents: setup.seats, advisor: advisor || byLevel(3) || "counting" });
  } catch (e) {
    $("setup-error").textContent = e.message;
    return;
  } finally {
    $("start").disabled = false;
  }
  hintsOn = !!advisor;
  store.set(`jouer:hints:${S.id}`, hintsOn);
  history.replaceState(null, "", `?partie=${S.id}`);
  beginPlay();
}

// =================================================================================================
// 2. Jeu
// =================================================================================================
let S = null; // état renvoyé par le serveur
let V = null; // ce qui est affiché : { rows, base, rp, seat: Map(p → { c, face }) } — décalé de S pendant l'animation
let hintsOn = true;
let hint = null; // conseil du serveur pour la décision en cours
let hintKey = null; // décision à laquelle `hint` répond
let hintLoading = null;
let selected = null;
let busy = false; // requête ou animation en cours
let waitRow = null; // { queue } : la table attend que je choisisse une rangée
let shownTurn = 1; // tour affiché pendant l'animation (S.turn avance dès la réponse du serveur)
let journal = []; // [{ round, turn, plays: [{p, c}], took: [{p, row, pen, reason}] }]
let names = [];

const isOver = () => S && (S.phase === "round_over" || S.phase === "game_over");
const nameOf = (p) => names[p] || (p === 0 ? "Toi" : `Joueur ${p + 1}`);
const colorOf = (p) => (p === 0 ? "var(--ink)" : COLORS[Math.min(p - 1, COLORS.length - 1)]);
const avatar = (p, name = nameOf(p)) => `<span class="avatar${p === 0 ? " me" : ""}" style="--c:${colorOf(p)}">${esc((name.trim()[0] || "?").toUpperCase())}</span>`;
const deckSize = () => (S.mode === "reduced" ? 10 * S.n_players + 4 : 104);

/** « Compteur », ou « Compteur 2 » quand plusieurs sièges ont le même bot. */
function makeNames() {
  const shorts = S.bots.map((spec, p) => (p === 0 ? "Toi" : botOf(spec).short));
  const seen = {};
  names = shorts.map((s, p) => {
    if (p === 0) return s;
    const dup = shorts.filter((x, q) => q > 0 && x === s).length > 1;
    seen[s] = (seen[s] || 0) + 1;
    return dup ? `${s} ${seen[s]}` : s;
  });
}

function syncView() {
  const over = isOver();
  V = {
    rows: S.rows.map((r) => [...r]),
    base: S.scores.map((s, p) => (over ? s - S.round_penalties[p] : s)),
    rp: [...S.round_penalties],
    seat: V?.seat && S.phase === "choose_row" ? V.seat : new Map(),
  };
}

function beginPlay() {
  makeNames();
  journal = store.get(`jouer:log:${S.id}`, []);
  hint = null;
  hintKey = null;
  selected = null;
  waitRow = null;
  syncView();
  buildPlaySeats();
  show("play");
  render();
  shownTurn = S.turn + 1;
  if (S.phase === "choose_row" && S.pending?.player === 0) {
    // Page rechargée pendant un choix de rangée : seule ma carte est connue.
    V.seat.set(0, { c: S.pending.card, face: true });
    waitRow = { queue: [] };
    renderSeats();
    render();
  }
  if (isOver()) openStats({ auto: true });
  else fetchHint();
}

// --- Mise en page : tout tient dans la fenêtre -------------------------------------------
function layout() {
  if ($("screen-play").hidden) return;
  placeSeats($("play-ring"));
  const dock = $("dock");
  const handW = narrow()
    ? Math.floor(clamp((dock.clientWidth - 20 - 9 * 4) / 10, 28, 56))
    : Math.floor(clamp(Math.min((dock.clientWidth - 260 - 9 * 8) / 10, viewH() * 0.075), 34, 66));
  document.documentElement.style.setProperty("--hand-w", `${handW}px`);
  const board = $("board");
  const rows = board.querySelector(".row-cards");
  if (!rows) return;
  const byW = ((rows.clientWidth - 5 * 6) / 6) * 1.42;
  let h;
  if (narrow()) h = Math.min(byW, 84);
  else h = Math.min((board.clientHeight - 3 * 6) / 4 - 10, byW, 150);
  h = Math.max(40, Math.floor(h));
  board.style.setProperty("--card-h", `${h}px`);
  board.style.setProperty("--card-w", `${Math.floor(h / 1.42)}px`);
}

// --- Sièges -------------------------------------------------------------------------------------
function seatEl(p) {
  const el = document.createElement("div");
  el.className = `tseat pseat${p === 0 ? " me" : ""}`;
  el.dataset.p = p;
  el.style.setProperty("--c", colorOf(p));
  const b = p === 0 ? null : botOf(S.bots[p]);
  el.innerHTML = `${p === 0 ? avatar(0) : tile(b, true)}<span class="ps-txt"><span class="ps-nm" title="${esc(p === 0 ? "Toi" : b.name)}">${esc(nameOf(p))}</span><span class="ps-score"><b></b><small></small></span></span><span class="ps-card"></span>`;
  return el;
}

function buildPlaySeats() {
  const ring = $("play-ring");
  ring.querySelectorAll(".pseat").forEach((el) => el.remove());
  for (let p = 0; p < S.n_players; p++) ring.appendChild(seatEl(p));
}

const seatOf = (p) => $("play-ring").querySelector(`.pseat[data-p="${p}"]`);

function renderSeats() {
  const tot = V.base.map((b, p) => b + V.rp[p]);
  const min = Math.min(...tot);
  const lead = tot.some((t) => t !== min);
  const thinking = busy && !waitRow && V.seat.size === 1 && V.seat.has(0);
  for (let p = 0; p < S.n_players; p++) {
    const el = seatOf(p);
    if (!el) continue;
    el.querySelector(".ps-score b").textContent = tot[p];
    const sm = el.querySelector(".ps-score small");
    sm.textContent = V.rp[p] ? `+${V.rp[p]}` : "+0";
    sm.classList.toggle("zero", !V.rp[p]);
    el.classList.toggle("danger", tot[p] >= 0.8 * S.target_score);
    el.title = `${nameOf(p)} : ${tot[p]} têtes (fin à ${S.target_score})`;
    el.querySelector(".ps-lead")?.remove();
    if (lead && tot[p] === min) el.insertAdjacentHTML("beforeend", '<span class="ps-lead">en tête</span>');
    el.classList.toggle("waiting", !!waitRow && p === 0);
    const box = el.querySelector(".ps-card");
    const s = V.seat.get(p);
    const want = s ? (s.face ? `f${s.c}` : "b") : thinking && p > 0 ? "t" : "s";
    if (box.dataset.k === want) continue;
    box.dataset.k = want;
    box.innerHTML = "";
    if (want === "s") box.appendChild(slotEl(false));
    else if (want === "t") {
      box.appendChild(cardBackEl());
      box.firstChild.classList.add("pondering");
    } else box.appendChild(s.face ? cardEl(s.c) : cardBackEl());
  }
}

// --- Rendu ----------------------------------------------------------------------------------------
function render() {
  renderTableHead();
  renderBoard();
  renderSeats();
  const over = isOver() && !busy;
  $("turn-panel").classList.toggle("ghosted", over);
  $("banner").hidden = !over;
  if (over) renderBanner();
  else renderHand();
  renderAdvisor();
  renderJournal();
}

function renderTableHead() {
  $("table-round").textContent = `Manche ${S.round}`;
  const done = isOver() && !busy;
  const shown = busy || waitRow ? shownTurn : Math.min(S.turn + 1, HAND);
  $("table-turn").textContent = done ? "terminée" : `Tour ${shown} / ${HAND}`;
  const doneTurns = done ? HAND : shown - 1;
  $("turn-pips").innerHTML = Array.from({ length: HAND }, (_, i) => `<i class="${i < doneTurns ? "done" : i === doneTurns && !done ? "now" : ""}"></i>`).join("");
  let note = "";
  if (waitRow) note = `Ton ${S.pending?.card ?? ""} est trop bas`;
  else note = `fin à ${S.target_score}${HEAD}`;
  $("table-note").innerHTML = note;
  $("table-note").classList.toggle("accent", !!waitRow);
}

function rowRange(rows, i) {
  const last = rows[i].at(-1);
  const higher = rows.map((r) => r.at(-1)).filter((x) => x > last);
  const hi = higher.length ? Math.min(...higher) - 1 : deckSize();
  return hi > last ? (hi === last + 1 ? `${hi}` : `${last + 1}–${hi}`) : "—";
}

function renderBoard() {
  const rows = V.rows;
  const el = $("board");
  el.innerHTML = "";
  const choosing = waitRow && !busy;
  const sugRow = choosing && hint?.decision === "row" && hintKey === decisionKey() ? hint.best : null;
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
    if (choosing) {
      r.classList.add("choosable");
      r.tabIndex = 0;
      r.setAttribute("role", "button");
      r.setAttribute("aria-label", `Ramasser la rangée ${i + 1}, ${pen} têtes`);
      r.insertAdjacentHTML("beforeend", `<button class="take" type="button" tabindex="-1">Ramasser · ${pen}${HEAD}</button>`);
      r.addEventListener("click", () => chooseRow(i));
      r.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), chooseRow(i)));
      if (sugRow === i) r.classList.add("suggested");
    }
    el.appendChild(r);
  });
  layout();
}

let handKey = null;
function renderHand() {
  const el = $("hand");
  const key = `${S.id}|${S.round}`;
  const fresh = key !== handKey;
  handKey = key;
  el.innerHTML = "";
  const locked = busy || !!waitRow || S.phase !== "choose_cards";
  el.classList.toggle("locked", locked);
  const h = hint?.decision === "card" && hintKey === decisionKey() ? hint : null;
  S.hand.forEach((c, i) => {
    if (busy && V.seat.get(0)?.c === c) return; // déjà partie sur la table
    const b = document.createElement("button");
    b.type = "button";
    b.className = "opt";
    b.dataset.card = c;
    b.style.animationDelay = `${i * 35}ms`;
    if (!fresh) b.style.animation = "none";
    if (c === selected) b.classList.add("selected");
    if (h?.best === c) b.classList.add("best");
    b.setAttribute("aria-pressed", c === selected);
    b.appendChild(cardEl(c));
    const m = document.createElement("span");
    m.className = "meta";
    const v = h?.values[String(c)];
    if (v !== undefined) {
      if (h.kind === "search") {
        m.textContent = signed(v);
        m.title = `Bilan estimé : ${signed(v)} têtes`;
      } else if (h.kind === "probability") {
        m.textContent = pct(v);
        m.title = "Probabilité donnée par le réseau";
      } else if (h.kind === "expected_penalty") {
        m.textContent = `${fmt(v)}`;
        m.title = `Coût espéré : ${fmt(v)} têtes`;
      }
    } else if (h?.kind === "search") {
      m.textContent = "—";
      m.classList.add("off");
      m.title = "Le réseau la juge peu prometteuse : elle n'a pas été simulée";
    }
    b.appendChild(m);
    b.addEventListener("click", () => {
      if (locked) return;
      selected = c;
      renderHand();
      renderAdvisor();
    });
    b.addEventListener("dblclick", () => {
      if (locked) return;
      selected = c;
      playCard();
    });
    el.appendChild(b);
  });
  $("play-card").disabled = locked || selected === null;
  $("hand-note").textContent = waitRow
    ? "Choisis la rangée à ramasser."
    : busy
    ? "Les cartes se posent…"
    : selected !== null
    ? `Tu poses le ${selected}.`
    : "Touche une carte, puis « Jouer ».";
}

function winnersText() {
  const min = Math.min(...S.scores);
  const w = S.scores.map((s, p) => (s === min ? p : -1)).filter((p) => p >= 0);
  if (w.length === 1 && w[0] === 0) return "Tu gagnes la partie !";
  if (w.includes(0)) return `Victoire partagée avec ${w.filter((p) => p).map(nameOf).join(" et ")}`;
  return `${w.map(nameOf).join(" et ")} ${w.length > 1 ? "gagnent" : "gagne"} la partie`;
}

function renderBanner() {
  const over = S.phase === "game_over";
  const mine = S.round_penalties[0];
  const best = Math.min(...S.round_penalties);
  $("banner-eyebrow").textContent = over ? "Partie terminée" : `Manche ${S.round} terminée`;
  $("banner-title").textContent = over
    ? winnersText()
    : mine === best
    ? `Manche gagnée : +${mine} pour toi`
    : `+${mine} pour toi, ${best} pour le meilleur`;
  $("banner-next").textContent = over ? "Nouvelle partie →" : "Manche suivante →";
}

// --- Conseil -----------------------------------------------------------------------------------
const decisionKey = () => `${S.id}|${S.round}|${S.turn}|${S.phase}|${S.pending?.card ?? ""}`;
const needsHint = () => S.phase === "choose_cards" || (S.phase === "choose_row" && S.pending?.player === 0);

function fetchHint() {
  if (!hintsOn || !needsHint()) return;
  const key = decisionKey();
  if (hintLoading === key || hintKey === key) return;
  hintLoading = key;
  api(`/api/games/${S.id}/hint`)
    .then((h) => {
      if (decisionKey() !== key) return;
      hint = h;
      hintKey = key;
      if (h.decision === "card" && (selected === null || !S.hand.includes(selected))) selected = h.best;
    })
    .catch((e) => {
      if (decisionKey() !== key) return;
      hint = { error: e.message };
      hintKey = key;
    })
    .finally(() => {
      if (hintLoading === key) hintLoading = null;
      if (decisionKey() !== key || $("screen-play").hidden) return;
      renderAdvisor();
      if (!busy) {
        renderHand();
        if (waitRow) renderBoard();
      }
    });
}

function renderAdvisor() {
  const el = $("advisor-panel");
  const head = `<div class="adv-head"><p class="eyebrow">Le conseil</p>${hintsOn ? `<span class="chip">${esc(botOf(S.advisor).name)}</span>` : ""}</div>`;
  let body;
  if (!hintsOn) {
    body = `<p class="idle">Tu joues sans conseil. Le bilan comparera quand même tes choix à ceux de la table.</p><button class="link-btn" type="button" data-hints-on>Activer les conseils →</button>`;
  } else if (isOver() && !busy) {
    body = `<p class="idle">${S.phase === "game_over" ? "La partie est finie." : "Manche terminée : les conseils reviennent à la prochaine donne."}</p>`;
  } else if (busy && !waitRow) {
    body = `<p class="idle">Les cartes se posent…</p>`;
  } else if (!needsHint()) {
    body = `<p class="idle">En attente.</p>`;
  } else if (hintKey !== decisionKey() || !hint) {
    const search = S.advisor.startsWith("search:");
    body = `<div class="thinking"><div class="shuffle">${'<div class="tc-back"></div>'.repeat(3)}</div><p>${search ? "Le Stratège imagine la suite de la manche…" : "Le conseiller réfléchit…"}</p></div>`;
  } else if (hint.error) {
    body = `<p class="error">${esc(hint.error)}</p><button class="btn ghost" type="button" data-retry>Réessayer</button>`;
  } else if (hint.decision === "row") {
    body = rowAdvice(hint);
  } else {
    body = cardAdvice(hint);
  }
  const key = `${hintKey}|${hint?.best ?? ""}|${!!waitRow}|${isOver()}|${hintsOn}`;
  el.classList.toggle("still", key === renderAdvisor.key);
  renderAdvisor.key = key;
  el.innerHTML = head + body;
  const big = el.querySelector("[data-big]");
  if (big) big.replaceWith(cardEl(+big.dataset.big));
  el.querySelectorAll(".cand[data-card]").forEach((row) =>
    row.addEventListener("click", () => {
      if (S.phase !== "choose_cards" || busy) return;
      selected = +row.dataset.card;
      renderHand();
      renderAdvisor();
    })
  );
  el.querySelectorAll(".cand[data-row]").forEach((row) => row.addEventListener("click", () => chooseRow(+row.dataset.row)));
  el.querySelector("[data-retry]")?.addEventListener("click", () => {
    hintKey = null;
    hint = null;
    fetchHint();
    renderAdvisor();
  });
  el.querySelector("[data-hints-on]")?.addEventListener("click", () => {
    hintsOn = true;
    store.set(`jouer:hints:${S.id}`, true);
    fetchHint();
    renderAdvisor();
  });
}

function rowAdvice(h) {
  const heads = V.rows.map((r) => rowPenalty(r));
  const max = Math.max(...heads, 1);
  const list = heads
    .map(
      (n, i) =>
        `<div class="cand${i === h.best ? " best" : ""}" data-row="${i}"><span class="n">R${i + 1}</span><span class="track"><span class="fill" style="width:${(n / max) * 100}%"></span></span><span class="v">${n}${HEAD}</span><span class="p">${h.kind === "probability" && h.values[i] !== undefined ? pct(h.values[i]) : ""}</span></div>`
    )
    .join("");
  return `<div class="adv-main"><div><p class="adv-say">Ramasse la <b>R${h.best + 1}</b></p>
    <dl class="kpis"><div class="kpi"><dt>Têtes ramassées</dt><dd>${heads[h.best]}${HEAD}</dd></div></dl></div></div>
    <div class="cands"><div class="cands-head"><span>Rangées</span><span>têtes</span></div>${list}</div>
    <p class="adv-foot">Le choix tient compte de ce que la rangée laissée en place offre aux autres.</p>`;
}

function cardAdvice(h) {
  const entries = Object.entries(h.values).map(([c, v]) => ({ c: +c, v }));
  let list = "";
  let kpi = "";
  let foot = "";
  const mine = selected !== null && selected !== h.best ? h.values[String(selected)] : undefined;
  if (h.kind === "search") {
    entries.sort((a, b) => b.v - a.v);
    const lo = Math.min(...entries.map((e) => e.v));
    const hi = Math.max(...entries.map((e) => e.v));
    const pos = (x) => (hi === lo ? 100 : clamp(((x - lo) / (hi - lo)) * 88 + 12, 0, 100));
    list = entries
      .map((e) => `<div class="cand${e.c === h.best ? " best" : ""}" data-card="${e.c}"><span class="n" data-pen="${penOf(e.c)}">${e.c}</span><span class="track"><span class="fill" style="width:${pos(e.v)}%"></span></span><span class="v">${signed(e.v)}</span><span class="p"></span></div>`)
      .join("");
    list = `<div class="cands"><div class="cands-head"><span>Cartes simulées</span><span>bilan estimé</span></div>${list}</div>`;
    kpi = `<div class="kpi" title="Valeur estimée par simulation, en têtes (plus haut = mieux)"><dt>Bilan estimé</dt><dd>${signed(h.values[String(h.best)])}${HEAD}</dd></div>`;
    foot =
      mine !== undefined
        ? `Ton choix, le ${selected} : ${signed(mine - h.values[String(h.best)])} tête(s) estimée(s) par rapport au conseil.`
        : selected !== null && selected !== h.best
        ? `Ton choix, le ${selected}, n'a pas été simulé : le réseau le juge peu prometteur.`
        : "Bilan relatif aux adversaires, simulé sur 32 suites de partie.";
  } else if (h.kind === "probability") {
    entries.sort((a, b) => b.v - a.v);
    list = `<div class="cands"><div class="cands-head"><span>Préférences du réseau</span><span></span></div>${entries
      .slice(0, 6)
      .map((e) => `<div class="cand${e.c === h.best ? " best" : ""}" data-card="${e.c}"><span class="n" data-pen="${penOf(e.c)}">${e.c}</span><span class="track"><span class="fill" style="width:${e.v * 100}%"></span></span><span class="v">${pct(e.v)}</span><span class="p"></span></div>`)
      .join("")}</div>`;
    kpi = `<div class="kpi"><dt>Confiance du réseau</dt><dd>${pct(h.values[String(h.best)] ?? 1)}</dd></div>`;
    foot = "Réseau seul : pas de simulation, donc pas d'estimation en têtes.";
  } else if (h.kind === "expected_penalty") {
    entries.sort((a, b) => a.v - b.v);
    const max = Math.max(...entries.map((e) => e.v), 0.1);
    list = `<div class="cands"><div class="cands-head"><span>Coût espéré</span><span>têtes</span></div>${entries
      .slice(0, 6)
      .map((e) => `<div class="cand${e.c === h.best ? " best" : ""}" data-card="${e.c}"><span class="n" data-pen="${penOf(e.c)}">${e.c}</span><span class="track"><span class="fill" style="width:${(e.v / max) * 100}%"></span></span><span class="v">${fmt(e.v)}</span><span class="p"></span></div>`)
      .join("")}</div>`;
    kpi = `<div class="kpi"><dt>Coût espéré</dt><dd>${fmt(h.values[String(h.best)])}${HEAD}</dd></div>`;
    foot = "Le Compteur estime les têtes que chaque carte risque de te coûter ce tour.";
  } else {
    foot = "Conseil d'une règle simple.";
  }
  return `<div class="adv-main"><span data-big="${h.best}"></span><div><p class="adv-say">Joue le <b>${h.best}</b></p></div></div>${kpi ? `<dl class="kpis">${kpi}</dl>` : ""}${list}<p class="adv-foot">${foot}</p>`;
}

// --- Journal ------------------------------------------------------------------------------------
function renderJournal() {
  const items = journal.filter((j) => j.round === S.round);
  if (!items.length) {
    $("journal").innerHTML = `<li><span></span><span class="empty">${S.round > 1 ? `Manche ${S.round} : les` : "Les"} tours joués s'afficheront ici.</span></li>`;
    return;
  }
  $("journal").innerHTML = items
    .slice()
    .reverse()
    .map((j) => {
      const plays = j.plays
        .map(({ p, c }) => `<span class="pl${p === 0 ? " me" : ""}" title="${esc(nameOf(p))}"><b data-pen="${penOf(c)}">${c}</b>${esc(nameOf(p))}</span>`)
        .join("");
      const took = j.took
        .map((t) => `<span class="took">${esc(nameOf(t.p))} ramasse R${t.row + 1} : +${t.pen}${HEAD}${t.reason === "sixth" ? " (6e carte)" : " (carte trop basse)"}</span>`)
        .join("");
      return `<li><span class="t">T${j.turn}</span><span class="plays">${plays}</span>${took}</li>`;
    })
    .join("");
}
const saveJournal = () => store.set(`jouer:log:${S.id}`, journal.slice(-120));

// --- Animation d'un tour -------------------------------------------------------------------------
async function flyCard(c, fromEl, toEl, { duration = 520, fade = false, arc = 46, face = true } = {}) {
  const a = box(fromEl);
  const b = box(toEl);
  fromEl.style.visibility = "hidden";
  if (motion.matches || !a.width) return;
  const ghost = face ? cardEl(c) : cardBackEl();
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

async function flipSeat(p) {
  const s = V.seat.get(p);
  const box = seatOf(p)?.querySelector(".ps-card");
  if (!s || !box) return;
  const back = box.querySelector(".card");
  if (back && !motion.matches) await back.animate([{ transform: "scaleX(1)" }, { transform: "scaleX(0)" }], { duration: 120, easing: "ease-in" }).finished;
  s.face = true;
  renderSeats();
  const face = box.querySelector(".card");
  if (face && !motion.matches) await face.animate([{ transform: "scaleX(0)" }, { transform: "scaleX(1)" }], { duration: 160, easing: "ease-out" }).finished;
}

function floatPen(p, pen) {
  const seat = seatOf(p);
  const anchor = seat?.querySelector(".ps-score b");
  if (!anchor) return;
  const r = box(anchor);
  const f = document.createElement("span");
  f.className = "float-pen";
  f.textContent = `+${pen}`;
  f.style.left = `${r.left - 6}px`;
  f.style.top = `${r.top - 6}px`;
  document.body.appendChild(f);
  setTimeout(() => f.remove(), 1300);
  seat.classList.remove("bump");
  void seat.offsetWidth;
  seat.classList.add("bump");
}

const rowCards = (r) => $("board").querySelector(`.row[data-row="${r}"] .row-cards`);
const seatCard = (p) => seatOf(p)?.querySelector(".ps-card .card");
function markNext(p) {
  document.querySelectorAll(".pseat.next").forEach((x) => x.classList.remove("next"));
  if (p !== null) seatOf(p)?.classList.add("next");
}

async function placeCard(p, c, r) {
  const slot = rowCards(r).children[V.rows[r].length];
  const src = seatCard(p);
  if (src && slot) await flyCard(c, src, slot);
  V.rows[r].push(c);
  V.seat.delete(p);
  renderBoard();
  renderSeats();
  rowCards(r).children[V.rows[r].length - 1]?.classList.add("land");
}

async function takeRow(p, c, r, pen) {
  const rowEl = $("board").querySelector(`.row[data-row="${r}"]`);
  rowEl.classList.add("flash");
  await wait(320);
  const target = seatOf(p)?.querySelector(".avatar, .bot") || rowEl;
  const cards = [...rowEl.querySelectorAll(".row-cards .card:not(.slot)")];
  await Promise.all(cards.map((el, k) => wait(k * 70).then(() => flyCard(+el.dataset.card, el, target, { duration: 620, fade: true, arc: 80 }))));
  V.rp[p] += pen;
  V.rows[r] = [];
  renderBoard();
  renderSeats();
  floatPen(p, pen);
  await wait(200);
  await placeCard(p, c, r);
}

/** Joue les événements reçus du serveur, un par un. */
async function animateEvents(events) {
  for (const ev of events) {
    if (ev.type === "revealed") {
      const plays = Object.entries(ev.cards).map(([p, c]) => ({ p: +p, c })).sort((a, b) => a.c - b.c);
      journal.push({ round: S.round, turn: ev.turn + 1, plays, took: [] });
      for (const { p, c } of plays) V.seat.set(p, { c, face: p === 0 });
      renderSeats();
      renderTableHead();
      await wait(240);
      const order = plays.filter(({ p }) => p !== 0);
      await Promise.all(order.map(({ p }, i) => wait(i * 80).then(() => flipSeat(p))));
      await wait(420);
    } else if (ev.type === "placed") {
      markNext(ev.player);
      await wait(160);
      await placeCard(ev.player, ev.card, ev.row);
      await wait(90);
    } else if (ev.type === "taken") {
      markNext(ev.player);
      journal.at(-1)?.took.push({ p: ev.player, row: ev.row, pen: ev.penalty, reason: ev.reason });
      await wait(160);
      await takeRow(ev.player, ev.card, ev.row, ev.penalty);
      await wait(90);
    }
  }
  markNext(null);
  saveJournal();
}

async function playCard() {
  if (busy || waitRow || selected === null || S.phase !== "choose_cards" || !S.hand.includes(selected)) return;
  const card = selected;
  busy = true;
  $("hand").classList.add("locked");
  shownTurn = S.turn + 1;
  // Ma carte part, face cachée, vers mon siège ; les bots réfléchissent.
  const from = $("hand").querySelector(`.opt[data-card="${card}"] .card`);
  V.seat.set(0, { c: card, face: false });
  renderSeats();
  const to = seatCard(0);
  if (from && to) {
    to.style.visibility = "hidden";
    await flyCard(card, from, to, { duration: 420, arc: 30 });
    to.style.visibility = "";
  }
  renderHand();
  renderAdvisor();
  let next;
  try {
    next = await api(`/api/games/${S.id}/play`, { card });
  } catch (e) {
    busy = false;
    V.seat.delete(0);
    render();
    return toast(e.message);
  }
  S = next;
  selected = null;
  if (S.phase === "choose_cards") fetchHint(); // le conseil du tour suivant se calcule pendant l'animation
  await animateEvents(S.events);
  await settle();
}

async function chooseRow(r) {
  if (busy || !waitRow) return;
  busy = true;
  waitRow = null;
  render();
  let next;
  try {
    next = await api(`/api/games/${S.id}/row`, { row: r });
  } catch (e) {
    busy = false;
    waitRow = { queue: [] };
    render();
    return toast(e.message);
  }
  S = next;
  if (S.phase === "choose_cards") fetchHint();
  await animateEvents(S.events);
  await settle();
}

/** Fin d'animation : attente d'un choix de rangée, ou retour à l'état du serveur. */
async function settle() {
  if (S.phase === "choose_row" && S.pending?.player === 0) {
    waitRow = { queue: [] };
    busy = false;
    markNext(0);
    render();
    fetchHint();
    if (narrow()) $("table").scrollIntoView({ behavior: motion.matches ? "auto" : "smooth", block: "nearest" });
    return;
  }
  await wait(280);
  busy = false;
  waitRow = null;
  syncView();
  renderSeats();
  render();
  if (isOver()) setTimeout(() => openStats({ auto: true, celebrate: true }), motion.matches ? 0 : 700);
}

async function nextRound() {
  if (S.phase === "game_over") return newGame();
  try {
    S = await api(`/api/games/${S.id}/next-round`, {});
  } catch (e) {
    return toast(e.message);
  }
  hint = null;
  hintKey = null;
  selected = null;
  handKey = null;
  syncView();
  show("play");
  render();
  fetchHint();
}

function newGame() {
  history.replaceState(null, "", location.pathname);
  S = null;
  renderSetup();
  show("setup");
}

// =================================================================================================
// 3. Bilan
// =================================================================================================
let statsTab = null;
let statsData = null;

async function openStats({ auto = false, celebrate = false } = {}) {
  if (!S) return;
  try {
    statsData = await api(`/api/games/${S.id}/stats`);
  } catch (e) {
    return toast(e.message === "Not Found" ? "Bilan indisponible : relance « python -m server »." : `Bilan indisponible : ${e.message}`, 6000);
  }
  const rounds = statsData.rounds;
  const over = S.phase === "game_over";
  if (auto || statsTab === null || (statsTab !== "game" && !rounds.some((r) => r.round === statsTab))) {
    statsTab = over || !rounds.length ? "game" : rounds.at(-1).round;
  }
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
    const alone = S.scores[0] === order[0].s && order.filter((o) => o.s === order[0].s).length === 1;
    title = alone ? "Victoire !" : `${winnersText()}.`;
    sub = `${nameOf(loser.p)} a atteint ${loser.s} têtes (fin à ${S.target_score}), en ${st.game.rounds_played} manche${st.game.rounds_played > 1 ? "s" : ""}.`;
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
    sub = "Les chiffres de la manche en cours s'arrêtent au dernier tour joué.";
  }
  $("st-eyebrow").textContent = eyebrow;
  $("st-title").textContent = title;
  $("st-sub").textContent = sub;
  $("st-next").hidden = !(over || roundOver);
  $("st-next").textContent = over ? "Nouvelle partie →" : "Manche suivante →";
  $("st-back").textContent = "Retour à la table";

  const tabs = [{ id: "game", label: over ? "La partie" : "Partie en cours" }, ...st.rounds.map((r) => ({ id: r.round, label: `Manche ${r.round}${r.done ? "" : " · en cours"}` }))];
  $("st-tabs").innerHTML = tabs.map((t) => `<button type="button" role="tab" data-tab="${t.id}" aria-selected="${t.id === statsTab}">${esc(t.label)}</button>`).join("");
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

// =================================================================================================
// Démarrage
// =================================================================================================
async function init() {
  document.querySelectorAll(".stepper button").forEach((b) =>
    b.addEventListener("click", () => {
      const inp = $(b.dataset.target);
      inp.value = clamp((Math.round(+inp.value) || 0) + +b.dataset.step, +inp.min || 1, +inp.max || 999);
      inp.dispatchEvent(new Event("input"));
    })
  );
  $("players").addEventListener("input", () => {
    const n = Math.round(+$("players").value);
    if (n >= 2 && n <= 10 && n !== setup.players) {
      setup.players = n;
      if (openSeat !== null && openSeat > n - 1) closeRoster();
      saveSetup();
      renderSetup();
    }
  });
  $("players").addEventListener("change", () => ($("players").value = setup.players));
  $("target").addEventListener("input", () => {
    const t = Math.round(+$("target").value);
    if (t >= 1) {
      setup.target = t;
      saveSetup();
      renderSummary();
    }
  });
  $("target").addEventListener("change", () => ($("target").value = setup.target));
  document.querySelectorAll("#mode button").forEach((b) =>
    b.addEventListener("click", () => {
      setup.mode = b.dataset.value;
      saveSetup();
      applyElo();
      renderAdvisorSelect();
      renderSetup();
    })
  );
  $("advisor").addEventListener("change", () => {
    setup.advisor = $("advisor").value;
    saveSetup();
    renderSummary();
  });
  $("roster").addEventListener("keydown", rosterKeys);
  document.addEventListener("pointerdown", (e) => {
    if (openSeat !== null && !e.target.closest("#roster, .seat-b")) closeRoster();
  });
  $("start").addEventListener("click", startGame);

  $("play-card").addEventListener("click", playCard);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && openSeat !== null) return closeRoster(true);
    if ($("screen-play").hidden || e.target.closest("input, select, textarea")) return;
    if (e.key === "Enter" && !e.target.closest("button, .row") && selected !== null) playCard();
  });
  $("banner-next").addEventListener("click", nextRound);
  $("banner-stats").addEventListener("click", () => openStats({ auto: true }));
  $("live-stats").addEventListener("click", () => openStats());
  $("st-back").addEventListener("click", () => {
    show("play");
    render();
  });
  $("st-next").addEventListener("click", nextRound);
  new ResizeObserver(() => layout()).observe($("col-main"));
  new ResizeObserver(() => placeSeats($("setup-ring"))).observe($("setup-ring"));
  addEventListener("resize", () => {
    layout();
    if (statsData && !$("screen-stats").hidden) renderStatsScreen();
  });

  let agents = [];
  try {
    ({ agents } = await api("/api/agents"));
  } catch (e) {
    toast(`Serveur injoignable : ${e.message}`);
  }
  ROSTER = buildRoster(agents);
  try {
    LADDER = await api("/api/ladder");
  } catch {
    LADDER = null;
  }
  applyElo();
  $("presets").innerHTML = PRESETS.map(
    (p, i) => `<button type="button" data-preset="${i}" title="${p.levels.map((l) => ROSTER.find((b) => b.lv === l)?.name).filter(Boolean).join(", ")}">${esc(p.label)}<span class="pl">${p.levels.map((l) => `<i style="background:var(--heat-${l - 1})"></i>`).join("")}</span></button>`
  ).join("");
  $("presets").querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => applyPreset(PRESETS[+b.dataset.preset].levels)));
  if (!setup.seats.length) setup.seats = [byLevel(3), byLevel(4), byLevel(5)].filter(Boolean);
  setup.players = clamp(setup.players || 4, 2, 10);
  if (setup.advisor === null) setup.advisor = byLevel(5) || byLevel(4) || byLevel(3) || "";
  renderAdvisorSelect();
  renderSetup();

  const params = new URLSearchParams(location.search);
  const id = params.get("partie");
  if (id) {
    try {
      S = await api(`/api/games/${id}`);
      hintsOn = store.get(`jouer:hints:${id}`, true);
      return beginPlay();
    } catch {
      history.replaceState(null, "", location.pathname);
    }
  }
  show("setup");
  if (params.has("autostart")) startGame();
}

init();
