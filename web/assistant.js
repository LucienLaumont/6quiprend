// Assistant de partie réelle : saisie de ce que voit le joueur, conseils du conseiller qui simule.

import { cardEl, parseCards, rowPenalty, slotEl } from "/static/cards.js";

const $ = (id) => document.getElementById(id);
let session = null; // état renvoyé par le serveur
let suggestion = null;
let selected = null; // carte choisie par le joueur pour ce tour
let loadingHint = false;

const name = (p) => (p === 0 ? "Toi" : `Joueur ${p + 1}`);

function agentLabel(spec) {
  if (spec.startsWith("search:")) return `Conseiller qui simule (${spec.split("?")[0].split("/").slice(-2, -1)[0]})`;
  if (spec.startsWith("rl:")) return `Réseau seul (${spec.split("/").slice(-2, -1)[0]})`;
  return { counting: "Heuristique counting", smallest_gap: "Heuristique plus petit écart", random: "Aléatoire" }[spec] || spec;
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail ? (typeof data.detail === "string" ? data.detail : "Saisie invalide") : `Erreur ${res.status}`);
  return data;
}

function preview(inputId, previewId) {
  const show = () => {
    const el = $(previewId);
    el.innerHTML = "";
    for (const c of parseCards($(inputId).value)) if (c >= 1 && c <= 104) el.appendChild(cardEl(c, { small: true }));
  };
  $(inputId).addEventListener("input", show);
  show();
}

// --- Rendu -------------------------------------------------------------------------

function renderBoard() {
  const el = $("board");
  el.innerHTML = "";
  const pending = session.phase === "choose_row" ? session.pending : null;
  session.rows.forEach((row, i) => {
    const r = document.createElement("div");
    r.className = "row";
    if (pending) {
      r.classList.add("choosable");
      r.addEventListener("click", () => chooseRow(i));
      if (pending.player === 0 && suggestion?.decision === "row" && suggestion.best === i) r.classList.add("suggested");
    }
    r.insertAdjacentHTML("beforeend", `<span class="label">${i + 1}</span>`);
    row.forEach((c) => r.appendChild(cardEl(c)));
    for (let k = row.length; k < 5; k++) r.appendChild(slotEl(false));
    r.appendChild(slotEl(true));
    r.insertAdjacentHTML("beforeend", `<span class="total">${rowPenalty(row)} tête${rowPenalty(row) > 1 ? "s" : ""}</span>`);
    el.appendChild(r);
  });
  $("board-sub").textContent = `Manche ${session.round} · tour ${Math.min(session.turn + 1, 10)}/10 · ${session.unseen} cartes encore inconnues`;
}

function renderAdvice() {
  const el = $("advice");
  if (session.phase === "choose_row") {
    const p = session.pending;
    if (p.player === 0) {
      el.innerHTML = suggestion?.decision === "row"
        ? `Ta carte ${p.card} est trop basse. Conseil : ramasse la <b>rangée ${suggestion.best + 1}</b> (${suggestion.rows[suggestion.best]} têtes), puis clique-la.`
        : `<span class="spinner">Ta carte ${p.card} est trop basse : le conseiller réfléchit…</span>`;
    } else {
      el.innerHTML = `${name(p.player)} a joué le <b>${p.card}</b>, plus bas que toutes les rangées : <b>clique la rangée qu'il a ramassée</b>.`;
    }
    return;
  }
  if (session.phase !== "choose_cards") {
    el.innerHTML = "";
    return;
  }
  if (loadingHint || !suggestion) {
    el.innerHTML = `<span class="spinner">Le conseiller simule des fins de partie…</span>`;
    return;
  }
  if (suggestion.decision === "card") {
    const best = suggestion.cards?.find((c) => c.card === suggestion.best);
    const second = suggestion.cards?.[1];
    let extra = "";
    if (best?.heads !== undefined && second) {
      const gap = best.heads - second.heads;
      extra = `<span class="muted">avance estimée sur la 2e option (${second.card}) : ${gap.toFixed(1)} tête${Math.abs(gap) >= 2 ? "s" : ""}</span>`;
    }
    el.innerHTML = `Conseil : joue le <b>${suggestion.best}</b> ${extra}`;
  }
}

function renderHand() {
  const el = $("hand");
  el.innerHTML = "";
  const byCard = Object.fromEntries((suggestion?.decision === "card" ? suggestion.cards || [] : []).map((c) => [c.card, c]));
  for (const c of session.hand) {
    const opt = document.createElement("div");
    opt.className = "opt";
    if (c === selected) opt.classList.add("selected");
    if (suggestion?.decision === "card" && suggestion.best === c) opt.classList.add("best");
    opt.appendChild(cardEl(c));
    const info = byCard[c];
    const hint = document.createElement("div");
    hint.className = "hint";
    if (info?.heads !== undefined) {
      hint.textContent = `${info.heads > 0 ? "+" : ""}${info.heads.toFixed(1)}`;
      hint.title = `Bilan estimé en têtes (± ${info.std_err.toFixed(1)}) ; plus haut = mieux`;
    } else if (info?.prior !== undefined) {
      hint.textContent = `${Math.round(info.prior * 100)} %`;
    } else if (suggestion?.kind === "search") {
      hint.textContent = "écartée";
      hint.title = "Le réseau la juge peu prometteuse : non simulée";
    }
    opt.appendChild(hint);
    opt.addEventListener("click", () => {
      selected = c;
      renderHand();
    });
    el.appendChild(opt);
  }
}

function renderOthers() {
  const el = $("others");
  if (el.childElementCount === session.n_players - 1) return; // conserve la saisie en cours
  el.innerHTML = "";
  for (let p = 1; p < session.n_players; p++) {
    el.insertAdjacentHTML("beforeend", `<label class="field">${name(p)}<input data-player="${p}" inputmode="numeric" autocomplete="off"></label>`);
  }
  const inputs = [...el.querySelectorAll("input")];
  inputs.forEach((inp, i) =>
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        if (i + 1 < inputs.length) inputs[i + 1].focus();
        else submitTurn();
      }
    })
  );
}

function renderScores() {
  $("score-title").textContent = `Scores (fin à ${session.target_score})`;
  $("scores").innerHTML = session.scores
    .map((s, p) => `<div><span>${name(p)}</span><span>${s}${session.round_penalties[p] ? ` <span class="muted">+${session.round_penalties[p]}</span>` : ""}</span></div>`)
    .join("");
  $("log").innerHTML = session.taken
    .slice()
    .reverse()
    .map((t) => `<div>${name(t.player)} ${t.reason === "sixth" ? `pose la 6e carte (${t.card})` : `joue ${t.card}, trop basse,`} : rangée ${t.row + 1}, ${t.penalty} tête${t.penalty > 1 ? "s" : ""}.</div>`)
    .join("") || `<div>Aucune rangée ramassée pour l'instant.</div>`;
}

function render() {
  const playing = session.phase === "choose_cards" || session.phase === "choose_row";
  const over = session.phase === "round_over" || session.phase === "game_over";
  $("play").style.display = session.phase === "setup" ? "none" : "grid";
  $("turn-panel").style.display = session.phase === "choose_cards" ? "" : "none";
  $("round-end").style.display = over ? "" : "none";
  if (over) {
    const best = Math.min(...session.scores);
    $("round-end-title").textContent = session.phase === "game_over"
      ? `Partie terminée : ${session.scores.map((s, p) => (s === best ? name(p) : null)).filter(Boolean).join(", ")} gagne${session.scores.filter((s) => s === best).length > 1 ? "nt" : ""} !`
      : `Fin de la manche ${session.round}`;
  }
  if (session.phase !== "setup") {
    renderBoard();
    renderScores();
  }
  if (playing) {
    renderAdvice();
    if (session.phase === "choose_cards") {
      renderHand();
      renderOthers();
    }
  }
}

// --- Actions ------------------------------------------------------------------------

async function refreshSuggestion() {
  suggestion = null;
  const needs = session.phase === "choose_cards" || (session.phase === "choose_row" && session.pending?.player === 0);
  if (!needs) return render();
  loadingHint = true;
  render();
  try {
    suggestion = await api(`/api/assist/${session.id}/suggest`);
    if (suggestion.decision === "card" && (selected === null || !session.hand.includes(selected))) selected = suggestion.best;
  } catch (e) {
    $("advice").textContent = e.message;
  }
  loadingHint = false;
  render();
}

async function start() {
  try {
    session = await api("/api/assist", {
      n_players: +$("players").value,
      mode: $("mode").value,
      target_score: +$("target").value,
      advisor: $("advisor").value,
    });
  } catch (e) {
    alert(e.message);
    return;
  }
  $("in-scores").value = Array(session.n_players).fill(0).join(" ");
  $("setup").style.display = "none";
  history.replaceState(null, "", `?session=${session.id}`); // recharger la page reprend la partie
  showRoundSetup();
}

async function resume(id) {
  try {
    session = await api(`/api/assist/${id}`);
  } catch {
    history.replaceState(null, "", location.pathname);
    return false;
  }
  $("setup").style.display = "none";
  if (session.phase === "setup") showRoundSetup();
  else await refreshSuggestion();
  return true;
}

function showRoundSetup() {
  $("round-setup").style.display = "";
  $("round-setup-title").textContent = session.round ? `Manche ${session.round + 1} : nouvelle distribution` : "Début de la première manche";
  if (session.scores.length) $("in-scores").value = session.scores.join(" ");
  $("in-hand").value = "";
  $("in-rows").value = "";
  $("in-played").value = "";
  $("in-turn").value = 1;
  $("pv-hand").innerHTML = "";
  $("pv-rows").innerHTML = "";
  $("round-error").textContent = "";
  $("in-hand").focus();
}

async function startRound() {
  const turn = Math.max(0, (+$("in-turn").value || 1) - 1);
  const body = {
    hand: parseCards($("in-hand").value),
    rows: parseCards($("in-rows").value),
    played: parseCards($("in-played").value),
    turn,
    scores: parseCards($("in-scores").value),
  };
  if (body.scores.length !== session.n_players) delete body.scores;
  try {
    session = await api(`/api/assist/${session.id}/round`, body);
  } catch (e) {
    $("round-error").textContent = e.message;
    return;
  }
  $("round-setup").style.display = "none";
  selected = null;
  $("others").innerHTML = "";
  await refreshSuggestion();
}

async function submitTurn() {
  const others = {};
  for (const inp of $("others").querySelectorAll("input")) {
    const v = parseCards(inp.value)[0];
    if (!v) {
      $("turn-error").textContent = `Saisis la carte de ${name(+inp.dataset.player)}.`;
      inp.focus();
      return;
    }
    others[inp.dataset.player] = v;
  }
  if (selected === null) {
    $("turn-error").textContent = "Choisis la carte que tu as jouée.";
    return;
  }
  try {
    session = await api(`/api/assist/${session.id}/turn`, { my_card: selected, others });
  } catch (e) {
    $("turn-error").textContent = e.message;
    return;
  }
  $("turn-error").textContent = "";
  $("others").innerHTML = "";
  selected = null;
  await refreshSuggestion();
  if (session.phase === "choose_cards") $("others").querySelector("input")?.focus();
}

async function chooseRow(row) {
  try {
    session = await api(`/api/assist/${session.id}/row`, { row });
  } catch (e) {
    alert(e.message);
    return;
  }
  await refreshSuggestion();
}

async function init() {
  const { agents } = await api("/api/agents");
  $("advisor").innerHTML = agents.map((a) => `<option value="${a}">${agentLabel(a)}</option>`).join("");
  $("advisor").value = agents.find((a) => a.startsWith("search:")) || agents[0];
  $("start").addEventListener("click", start);
  $("start-round").addEventListener("click", startRound);
  $("submit-turn").addEventListener("click", submitTurn);
  $("next-round").addEventListener("click", () => {
    $("round-end").style.display = "none";
    showRoundSetup();
  });
  preview("in-hand", "pv-hand");
  preview("in-rows", "pv-rows");
  const id = new URLSearchParams(location.search).get("session");
  if (id) await resume(id);
}

init();
