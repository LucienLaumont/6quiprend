// Interface de jeu : partie contre les IA, avec conseils optionnels.

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ROW_LIMIT = 5;

let game = null; // dernier état renvoyé par le serveur
let board = []; // rangées affichées (rejouées événement par événement)
let revealed = {}; // joueur -> carte révélée ce tour
let consumed = new Set(); // cartes révélées déjà posées
let busy = false;
let hint = null;

function bullheads(c) {
  if (c === 55) return 7;
  if (c % 11 === 0) return 5;
  if (c % 10 === 0) return 3;
  if (c % 5 === 0) return 2;
  return 1;
}

const rowPenalty = (row) => row.reduce((a, c) => a + bullheads(c), 0);
const name = (p) => game.players[p];

function agentLabel(spec) {
  if (spec.startsWith("rl:")) return `IA entraînée (${spec.split("/").slice(-2, -1)[0]})`;
  return { counting: "Heuristique counting", smallest_gap: "Heuristique plus petit écart", random: "Aléatoire" }[spec] || spec;
}

function cardEl(c, { small = false, isNew = false } = {}) {
  const pen = bullheads(c);
  const d = document.createElement("div");
  d.className = `card${small ? " small" : ""}${isNew ? " new" : ""}`;
  d.dataset.pen = pen;
  d.dataset.card = c;
  d.setAttribute("aria-label", `Carte ${c}, ${pen} tête${pen > 1 ? "s" : ""}`);
  d.innerHTML = `<div class="band">${'<span class="pip"></span>'.repeat(pen)}</div><div class="num">${c}</div><div class="corner">${pen}</div>`;
  return d;
}

function slotEl(danger) {
  const d = document.createElement("div");
  d.className = `card slot${danger ? " danger" : ""}`;
  return d;
}

// --- Rendu -------------------------------------------------------------------------

function renderBoard({ newCard = null, flashRow = null } = {}) {
  const el = $("board");
  el.innerHTML = "";
  const humanChooses = !busy && game.phase === "choose_row" && game.pending?.player === 0;
  board.forEach((row, i) => {
    const r = document.createElement("div");
    r.className = "row";
    if (humanChooses) {
      r.classList.add("choosable");
      r.title = `Ramasser cette rangée (${rowPenalty(row)} têtes)`;
      r.addEventListener("click", () => chooseRow(i));
      if (hint?.decision === "row" && hint.best === i) r.classList.add("suggested");
    }
    if (flashRow === i) r.classList.add("flash");
    r.insertAdjacentHTML("beforeend", `<span class="label">${i + 1}</span>`);
    row.forEach((c) => r.appendChild(cardEl(c, { isNew: c === newCard })));
    for (let k = row.length; k < ROW_LIMIT; k++) r.appendChild(slotEl(false));
    r.appendChild(slotEl(true));
    let total = `${rowPenalty(row)} tête${rowPenalty(row) > 1 ? "s" : ""}`;
    if (humanChooses && hint?.decision === "row") {
      const v = hint.values[String(i)];
      if (v !== undefined) total += ` · conseil ${Math.round(v * 100)} %`;
    }
    r.insertAdjacentHTML("beforeend", `<span class="total">${total}</span>`);
    el.appendChild(r);
  });
}

function renderReveal() {
  const el = $("reveal");
  el.innerHTML = "";
  const entries = Object.entries(revealed).sort((a, b) => a[1] - b[1]);
  if (!entries.length) {
    el.innerHTML = `<span class="muted">Les cartes jouées apparaîtront ici, dans l'ordre où elles sont posées.</span>`;
    return;
  }
  for (const [p, c] of entries) {
    const item = document.createElement("div");
    item.className = `item${consumed.has(c) ? " done" : ""}`;
    item.appendChild(cardEl(c, { small: true }));
    item.insertAdjacentHTML("beforeend", `<div class="who">${name(+p)}</div>`);
    el.appendChild(item);
  }
}

function renderHand() {
  const el = $("hand");
  el.innerHTML = "";
  const canPlay = !busy && game.phase === "choose_cards";
  el.classList.toggle("locked", !canPlay);
  const cardHint = canPlay && hint?.decision === "card" ? hint : null;
  for (const c of game.hand) {
    const wrap = document.createElement("div");
    wrap.className = "slot-wrap";
    const card = cardEl(c);
    if (canPlay) card.addEventListener("click", () => play(c));
    const h = document.createElement("div");
    h.className = "hint";
    if (cardHint) {
      const v = cardHint.values[String(c)];
      const best = cardHint.best === c;
      if (best) card.classList.add("best");
      h.classList.toggle("best", best);
      if (cardHint.kind === "probability") {
        h.innerHTML = `${Math.round(v * 100)} %<div class="bar"><span style="width:${Math.round(v * 100)}%"></span></div>`;
      } else if (cardHint.kind === "expected_penalty") {
        h.textContent = `≈ ${v.toFixed(1)} tête${v >= 2 ? "s" : ""}`;
      } else if (best) {
        h.textContent = "conseillée";
      }
    }
    wrap.append(card, h);
    el.appendChild(wrap);
  }
}

function renderScores() {
  $("round-title").textContent = `Manche ${game.round}`;
  $("round-sub").textContent = `${game.n_players} joueurs · mode ${game.mode === "reduced" ? "réduit" : "complet"} · fin à ${game.target_score} · tour ${Math.min(game.turn + 1, 10)}/10`;
  $("scores").innerHTML = game.players
    .map((n, p) => `<div class="score${p === 0 ? " me" : ""}"><span>${n}</span><span>${game.scores[p]}<span class="r">${game.round_penalties[p] ? `+${game.round_penalties[p]}` : ""}</span></span></div>`)
    .join("");
}

function renderMessage() {
  let msg = "";
  if (busy) msg = "…";
  else if (game.phase === "choose_cards") msg = "Choisis une carte à jouer.";
  else if (game.phase === "choose_row" && game.pending?.player === 0)
    msg = `Ta carte ${game.pending.card} est plus basse que toutes les rangées : clique sur la rangée à ramasser.`;
  $("message").textContent = msg;
}

function renderAll(opts) {
  renderBoard(opts);
  renderReveal();
  renderHand();
  renderScores();
  renderMessage();
}

function log(text, me = false) {
  const d = document.createElement("div");
  d.textContent = text;
  if (me) d.className = "me";
  $("log").prepend(d);
}

// --- Conseils ------------------------------------------------------------------------

async function refreshHint() {
  hint = null;
  const human = game && (game.phase === "choose_cards" || (game.phase === "choose_row" && game.pending?.player === 0));
  if ($("show-hint").checked && human && !busy) {
    const res = await fetch(`/api/games/${game.id}/hint`);
    if (res.ok) hint = await res.json();
  }
  renderBoard();
  renderHand();
}

// --- Animation des événements ------------------------------------------------------

async function replay(events) {
  for (const e of events) {
    if (e.type === "revealed") {
      revealed = Object.fromEntries(Object.entries(e.cards).map(([p, c]) => [p, c]));
      consumed = new Set();
      renderReveal();
      await sleep(650);
    } else if (e.type === "placed") {
      board[e.row].push(e.card);
      consumed.add(e.card);
      renderBoard({ newCard: e.card });
      renderReveal();
      await sleep(420);
    } else if (e.type === "taken") {
      board[e.row] = [e.card];
      consumed.add(e.card);
      const why = e.reason === "sixth" ? `pose la 6e carte (${e.card})` : `joue ${e.card}, trop basse,`;
      log(`${name(e.player)} ${why} et ramasse la rangée ${e.row + 1} : ${e.penalty} tête${e.penalty > 1 ? "s" : ""}.`, e.player === 0);
      game.round_penalties[e.player] += e.penalty;
      renderScores();
      renderBoard({ newCard: e.card, flashRow: e.row });
      renderReveal();
      await sleep(900);
    }
  }
}

async function apply(state, { animate = true } = {}) {
  const prev = game;
  if (animate && prev) {
    busy = true;
    game = { ...state, round_penalties: [...prev.round_penalties], scores: prev.scores, phase: prev.phase, hand: state.hand };
    renderAll();
    await replay(state.events);
    busy = false;
  }
  game = state;
  board = state.rows.map((r) => [...r]);
  renderAll();
  if (state.phase === "round_over" || state.phase === "game_over") showRoundEnd();
  else await refreshHint();
}

// --- Actions ------------------------------------------------------------------------

async function post(path, body) {
  const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    alert(err.detail || `Erreur ${res.status}`);
    return null;
  }
  return res.json();
}

async function play(card) {
  if (busy) return;
  busy = true;
  renderHand();
  const state = await post(`/api/games/${game.id}/play`, { card });
  busy = false;
  if (state) await apply(state);
  else renderAll();
}

async function chooseRow(row) {
  if (busy) return;
  busy = true;
  const state = await post(`/api/games/${game.id}/row`, { row });
  busy = false;
  if (state) await apply(state);
}

function showRoundEnd() {
  const over = game.phase === "game_over";
  const rows = game.players
    .map((n, p) => `<tr${p === 0 ? ' style="font-weight:650"' : ""}><td>${n}${game.winners.includes(p) ? " 🏆" : ""}</td><td>+${game.round_penalties[p]}</td><td>${game.scores[p]}</td></tr>`)
    .join("");
  const title = over
    ? game.winners.includes(0) ? "Partie terminée : tu gagnes !" : `Partie terminée : victoire de ${game.winners.map(name).join(", ")}`
    : `Fin de la manche ${game.round}`;
  $("overlay-content").innerHTML = `<h2>${title}</h2>
    <table><tr><td class="muted">Joueur</td><td class="muted">Manche</td><td class="muted">Total</td></tr>${rows}</table>
    <button class="primary" id="overlay-btn">${over ? "Nouvelle partie" : "Manche suivante"}</button>`;
  $("overlay").style.display = "grid";
  $("overlay-btn").addEventListener("click", async () => {
    $("overlay").style.display = "none";
    if (over) {
      $("setup-panel").scrollIntoView({ behavior: "smooth" });
      return;
    }
    const state = await post(`/api/games/${game.id}/next-round`);
    if (state) {
      revealed = {};
      log(`— Manche ${state.round} —`);
      await apply(state, { animate: false });
    }
  });
}

async function start() {
  const body = {
    n_players: +$("players").value,
    mode: $("mode").value,
    target_score: +$("target").value,
    opponent: $("opponent").value,
    advisor: $("advisor").value,
  };
  const state = await post("/api/games", body);
  if (!state) return;
  game = null;
  revealed = {};
  $("log").innerHTML = "";
  log(`Partie lancée contre : ${agentLabel(body.opponent)}.`);
  $("game").style.display = "grid";
  await apply(state, { animate: false });
}

async function init() {
  const { agents } = await fetch("/api/agents").then((r) => r.json());
  for (const id of ["opponent", "advisor"]) {
    $(id).innerHTML = agents.map((a) => `<option value="${a}">${agentLabel(a)}</option>`).join("");
  }
  $("start").addEventListener("click", start);
  $("show-hint").addEventListener("change", refreshHint);

  // Raccourci : /?autostart&hint lance directement une partie (avec les conseils affichés).
  const params = new URLSearchParams(location.search);
  if (params.has("hint")) $("show-hint").checked = true;
  if (params.has("autostart")) start();
}

init();
