// Bilan de l'assistant : une manche ou la partie entière.
// Données : GET /api/assist/{id}/stats (server/assist_stats.py). On rend, on branche le survol et les dépliages.
// L'essentiel est à l'écran (classement, course aux têtes ou tour par tour, faits marquants) ; le reste s'ouvre
// là où l'on regarde : la fiche d'un joueur au clic sur sa ligne, les écarts au conseil au clic sur leur tuile,
// les cartes jouées sur demande. Survoler un joueur le met en avant partout.

import { bullheads } from "/static/cards.js";

const HEAT = ["#6a3fb5", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"];
/** Têtes ramassées en un tour -> palier de l'échelle de chaleur (séquentielle). */
const HEAT_STEPS = [
  [2, "1–2"],
  [4, "3–4"],
  [7, "5–7"],
  [12, "8–12"],
  [Infinity, "13+"],
];
const heatIdx = (h) => HEAT_STEPS.findIndex(([max]) => h <= max);
const fmt = (x, d = 1) => x.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
const signed = (x, d = 1) => `${x > 0 ? "+" : x < 0 ? "−" : "±"}${fmt(Math.abs(x), d)}`;
const plural = (n, one, many = `${one}s`) => `${n} ${n > 1 ? many : one}`;

/** Ce qui est déplié, gardé d'un rendu à l'autre (onglets, redimensionnement). */
const view = { open: null, cards: false, devs: false, tab: undefined };

export function renderStats(root, st, tab, ui) {
  const r = tab === "game" ? null : st.rounds.find((x) => x.round === tab);
  // Même onglet : on ne rejoue pas les entrées en fondu à chaque dépliage.
  root.classList.toggle("still", view.tab === tab);
  view.tab = tab;
  root.innerHTML = r ? roundView(r, st, ui) : gameView(st, ui);
  drawRace(root, st, ui);
  wire(root, () => renderStats(root, st, tab, ui));
}

// --- Partie ------------------------------------------------------------------------------------
function gameView(st, ui) {
  if (!st.rounds.length) return `<p class="st-empty">Le bilan se remplira dès le premier tour révélé.</p>`;
  const g = st.game;
  const R = st.rounds;
  const T = st.target_score;
  const done = g.rounds_played;
  const ranked = [...g.players].sort((a, b) => a.score - b.score || a.player - b.player);
  // Gagnant(s) de chaque manche terminée : le moins de têtes.
  const wins = R.map((r) => (r.done ? Math.min(...r.players.map((p) => p.heads)) : null));
  const head = `<span>#</span><span>Joueur</span>${R.map((r) => `<span class="c">M${r.round}${r.done ? "" : "·"}</span>`).join("")}<span class="c">Total</span>`;
  const rows = ranked
    .map((p) => {
      const cells = p.by_round
        .map((h, i) => {
          const r = R[i];
          const win = wins[i] !== null && h === wins[i];
          return `<span class="c rd${win ? " win" : ""}${r.done ? "" : " live"}" title="Manche ${r.round}${r.done ? "" : " (en cours)"} : ${plural(h, "tête")}${win ? " · gagnée" : ""}">${h}</span>`;
        })
        .join("");
      const b = p.biggest;
      const kpis = [
        ["Manches gagnées", `${p.round_wins}/${done}`],
        ["Moyenne / manche", fmt(p.avg)],
        ["Rangées", p.takes, p.takes ? `${p.sixth} en 6<sup>e</sup> · ${p.lowest} basse${p.lowest > 1 ? "s" : ""}` : ""],
        ["Plus grosse prise", b ? `+${b.penalty}` : "—", b ? `M${b.round}·T${b.turn}` : ""],
        ["Tours sans tête", `${p.clean_turns}/${p.turns}`],
      ];
      if (p.player === ui.me && g.advice.total) kpis.push(["Conseils suivis", `${g.advice.followed}/${g.advice.total}`]);
      return rankRow(p.player, g.ranks[p.player], cells, total(p.score, T), kpis, ui);
    })
    .join("");
  const devs = R.flatMap(deviations);
  const chart = g.timeline.length >= 2;
  return `
    <div class="bl-main${chart ? "" : " solo"}">
      <section class="st-sec">
        <div class="st-sec-hd"><h2 class="cap strong">Classement</h2><span class="note"><b class="key-win">▲</b> manche gagnée</span></div>
        <div class="rk" style="--cols:${R.length};--tcol:56px">${`<div class="rk-head">${head}</div>`}${rows}</div>
      </section>
      ${
        chart
          ? `<section class="st-sec race-sec">
        <div class="st-sec-hd"><h2 class="cap strong">Course aux têtes</h2><span class="note">cumul après chaque manche</span></div>
        <div class="race" data-race></div>
      </section>`
          : ""
      }
    </div>
    ${facts(gameAwards(st), g.advice, devs, ui, true)}`;
}

// --- Manche ------------------------------------------------------------------------------------
function roundView(r, st, ui) {
  if (!r.turns.length) return `<p class="st-empty">Aucun tour révélé dans cette manche pour l'instant.</p>`;
  const T = st.target_score;
  const ranked = [...r.players].sort((a, b) => a.heads - b.heads || a.player - b.player);
  const head = `<span>#</span><span>Joueur</span>${r.turns.map((t) => `<span class="c">T${t.turn}</span>`).join("")}<span class="c">Manche</span><span class="c">Total</span>`;
  const rows = ranked
    .map((p) => {
      const showCards = view.cards || view.open === p.player;
      const cells = r.turns
        .map((t, i) => {
          const card = p.cards[i];
          const h = p.per_turn[i];
          const dev = p.player === ui.me && t.advised !== null && card !== t.advised;
          const tip = `Tour ${t.turn} : ${card}${h ? ` · +${h} têtes` : ""}${dev ? ` · conseil ${t.advised}` : ""}`;
          const hit = h ? `<i class="hit${heatIdx(h) >= 3 ? " lt" : ""}" style="--h:${HEAT[heatIdx(h)]}">+${h}</i>` : `<i class="hit none"></i>`;
          return `<span class="c tc-c${dev ? (showCards ? " dev" : " dev mark") : ""}" title="${ui.esc(tip)}">${showCards ? `<b class="cd" data-pen="${bullheads(card)}">${card}</b>` : ""}${hit}</span>`;
        })
        .join("");
      const b = p.biggest;
      const kpis = [
        ["Rangées", p.takes, p.takes ? `${p.sixth} en 6<sup>e</sup> · ${p.lowest} basse${p.lowest > 1 ? "s" : ""}` : ""],
        ["Plus grosse prise", b ? `+${b.penalty}` : "—", b ? `T${b.turn}·R${b.row + 1}` : ""],
        ["Tours sans tête", `${p.clean_turns}/${p.per_turn.length}`],
        ["Total avant la manche", `${p.total - p.heads}`],
      ];
      if (p.player === ui.me && r.advice.total) kpis.push(["Conseils suivis", `${r.advice.followed}/${r.advice.total}`]);
      const manche = `<span class="c mh">${p.heads}</span>`;
      return rankRow(p.player, p.rank, cells + manche, total(p.total, T), kpis, ui);
    })
    .join("");
  const devMark = r.turns.some((t) => t.advised !== null) ? `<span><b class="dev-key"></b>autre carte que le conseil</span>` : "";
  return `
    <section class="st-sec">
      <div class="st-sec-hd">
        <h2 class="cap strong">Tour par tour</h2>
        <div class="st-tools">
          <span class="heat-legend">${HEAT_STEPS.map(([, label], i) => `<i style="--h:${HEAT[i]}"></i>${label}`).join("")}${devMark}</span>
          <button type="button" class="toggle" data-toggle="cards" aria-pressed="${view.cards}">Cartes jouées</button>
        </div>
      </div>
      <div class="rk round" style="--cols:${r.turns.length + 1};--tcol:minmax(38px,1fr)">${`<div class="rk-head">${head}</div>`}${rows}</div>
    </section>
    ${facts(roundAwards(r), r.advice, deviations(r), ui, false)}`;
}

function deviations(r) {
  const mine = r.players[0];
  return r.turns
    .map((t, i) => ({ round: r.round, turn: t.turn, played: mine.cards[i], advised: t.advised, gap: t.gap }))
    .filter((d) => d.advised !== null && d.played !== d.advised);
}

// --- Ligne du classement : l'essentiel, et la fiche dépliée au clic ---------------------------------
function total(score, T) {
  return `<span class="c tot${score >= T ? " out" : ""}" title="${score} têtes sur ${T}">${score}<small>/${T}</small></span>`;
}

function rankRow(p, rank, cells, tot, kpis, ui) {
  const open = view.open === p;
  return `<div class="rk-item${open ? " open" : ""}${p === ui.me ? " me" : ""}" data-p="${p}" style="--c:${ui.colorOf(p)}">
    <div class="rk-line">
      <span class="rank mono${rank === 1 ? " first" : ""}">${rank}</span>
      <button type="button" class="who" data-open="${p}" aria-expanded="${open}" title="${open ? "Replier" : "Voir le détail"}">${ui.avatar(p)}<span class="nm">${ui.esc(ui.nameOf(p))}</span><i class="chev" aria-hidden="true"></i></button>
      ${cells}${tot}
    </div>
    ${
      open
        ? `<dl class="rk-more">${kpis.map(([k, v, s]) => `<div><dt>${k}</dt><dd class="mono">${v}${s ? `<small>${s}</small>` : ""}</dd></div>`).join("")}</dl>`
        : ""
    }
  </div>`;
}

// --- Faits marquants : distinctions et conseiller, une rangée de tuiles ------------------------------
// Dans la valeur d'une distinction, « § » marque l'icône de tête.
function facts(awards, a, devs, ui, game) {
  const tiles = awards.map(
    (w) => `<div class="fact" title="${ui.esc(w.hint)}"><span class="cap accent">${w.title}</span><b class="who-l">${w.who
      .map((p) => `${ui.avatar(p.player)}<span>${ui.esc(ui.nameOf(p.player))}</span>`)
      .join('<span class="and">et</span>')}</b><span class="val mono">${w.value.replace("§", ui.head)}</span></div>`
  );
  let adv;
  if (!a.total) adv = `<div class="fact adv"><span class="cap">Conseils suivis</span><b class="big mono">—</b><span class="val">aucun conseil reçu</span></div>`;
  else {
    const gap = a.gap !== null ? ` · ${signed(a.gap)}${ui.head}` : "";
    const body = `<span class="cap">Conseils suivis</span><b class="big mono">${a.followed}<small>/${a.total}</small></b><span class="val mono">${
      devs.length ? `${plural(devs.length, "écart")}${gap}` : "tous suivis"
    }</span><span class="track"><i style="width:${(100 * a.followed) / a.total}%"></i></span>`;
    adv = devs.length
      ? `<button type="button" class="fact adv" data-toggle="devs" aria-expanded="${view.devs}" title="Voir les tours où tu t'es écarté du conseil">${body}<i class="chev" aria-hidden="true"></i></button>`
      : `<div class="fact adv">${body}</div>`;
  }
  const list =
    view.devs && devs.length
      ? `<div class="devs-panel"><p class="cap">Tour · joué → conseillé · écart estimé${a.gap !== null ? " (négatif = moins bien que le conseil)" : ""}</p><ul class="devs">${devs
          .map(
            (d) =>
              `<li title="Tu as joué ${d.played}, le conseil était ${d.advised}"><span class="mono t">${game ? `M${d.round}·` : ""}T${d.turn}</span><b class="cd" data-pen="${bullheads(
                d.played
              )}">${d.played}</b><span class="to">→</span><b class="cd adv" data-pen="${bullheads(d.advised)}">${d.advised}</b><span class="mono gap">${
                d.gap === null ? "—" : `${signed(d.gap)}${ui.head}`
              }</span></li>`
          )
          .join("")}</ul></div>`
      : "";
  return `<section class="st-sec"><div class="facts">${tiles.join("")}${adv}</div>${list}</section>`;
}

/** Ceux qui partagent la meilleure valeur ; null si personne ne se détache (plus de deux ex aequo). */
function leaders(list, value, better = (a, b) => a > b, ok = () => true) {
  const vals = list.map(value);
  let best = null;
  for (const v of vals) if (v !== null && ok(v) && (best === null || better(v, best))) best = v;
  if (best === null) return null;
  const who = list.filter((_, i) => vals[i] === best);
  return who.length <= 2 ? { who, best } : null;
}

function roundAwards(r) {
  const P = r.players;
  const out = [];
  const zero = P.filter((p) => p.heads === 0);
  if (zero.length && zero.length < P.length) out.push({ title: "Sans une tête", who: zero, value: "0§", hint: "Aucune rangée ramassée de toute la manche" });
  else {
    const clean = leaders(P, (p) => p.heads, (a, b) => a < b);
    if (clean) out.push({ title: "Main propre", who: clean.who, value: `${clean.best}§`, hint: "Le moins de têtes de la manche" });
  }
  const big = leaders(P, (p) => p.biggest?.penalty ?? null);
  if (big) {
    const b = big.who[0].biggest;
    out.push({ title: "Gros ramassage", who: big.who, value: `+${b.penalty}§${big.who.length === 1 ? ` · T${b.turn}·R${b.row + 1}` : ""}`, hint: "La plus grosse rangée ramassée d'un coup" });
  }
  const vac = leaders(P, (p) => p.takes, undefined, (v) => v >= 2);
  if (vac) out.push({ title: "Aspirateur", who: vac.who, value: `${vac.best} rangées`, hint: "Le plus de rangées ramassées" });
  const low = leaders(P, (p) => p.lowest, undefined, (v) => v >= 1);
  if (low) out.push({ title: "Sous la barre", who: low.who, value: plural(low.best, "carte"), hint: "Cartes plus basses que tout le plateau" });
  return out;
}

function gameAwards(st) {
  const P = st.game.players;
  const done = st.game.rounds_played;
  const out = [];
  const king = leaders(P, (p) => p.round_wins, undefined, (v) => v >= 1 && done >= 2);
  if (king) out.push({ title: "Roi des manches", who: king.who, value: `${king.best}/${done}`, hint: "Le plus de manches gagnées" });
  const steady = leaders(P, (p) => (p.by_round.length >= 2 ? p.worst_round : null), (a, b) => a < b);
  if (steady) out.push({ title: "Le plus régulier", who: steady.who, value: `≤ ${steady.best}§`, hint: `Jamais plus de ${steady.best} têtes en une manche` });
  const big = leaders(P, (p) => p.biggest?.penalty ?? null);
  if (big) {
    const b = big.who[0].biggest;
    out.push({ title: "Gros ramassage", who: big.who, value: `+${b.penalty}§${big.who.length === 1 ? ` · M${b.round}·T${b.turn}` : ""}`, hint: "La plus grosse rangée ramassée d'un coup" });
  }
  const vac = leaders(P, (p) => p.takes, undefined, (v) => v >= 2);
  if (vac) out.push({ title: "Aspirateur", who: vac.who, value: `${vac.best} rangées`, hint: "Le plus de rangées ramassées" });
  const low = leaders(P, (p) => p.lowest, undefined, (v) => v >= 2);
  if (low) out.push({ title: "Sous la barre", who: low.who, value: `${low.best} cartes`, hint: "Cartes plus basses que tout le plateau" });
  return out;
}

// --- Course aux têtes : dessinée à la taille de sa case, qui suit la hauteur du classement -------------
function drawRace(root, st, ui) {
  const box = root.querySelector("[data-race]");
  if (!box) return;
  const tl = st.game.timeline;
  const n = st.n_players;
  const W = Math.max(320, box.clientWidth);
  const H = Math.max(240, box.clientHeight || 280);
  const m = { l: 34, r: 112, t: 16, b: 28 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const T = st.target_score;
  const top = Math.max(T, ...tl.flat()) * 1.06;
  const x = (i) => m.l + (iw * i) / (tl.length - 1);
  const y = (v) => m.t + ih - (ih * v) / top;
  const step = top > 120 ? 40 : top > 60 ? 20 : 10;
  const grid = [];
  for (let v = 0; v <= top; v += step) grid.push(`<line x1="${m.l}" x2="${m.l + iw}" y1="${y(v)}" y2="${y(v)}" class="g"/><text x="${m.l - 8}" y="${y(v) + 4}" class="ax" text-anchor="end">${v}</text>`);
  const labels = tl.map((_, i) => {
    const r = st.rounds[i - 1];
    return `<text x="${x(i)}" y="${H - 8}" class="ax" text-anchor="middle">${i === 0 ? "Départ" : `M${r.round}${r.done ? "" : "·"}`}</text>`;
  });
  const live = !st.rounds.at(-1).done;
  // Toi en dernier (au-dessus).
  const order = [...Array(n).keys()].sort((a, b) => (a === ui.me) - (b === ui.me) || a - b);
  const lines = order
    .map((p) => {
      const pts = tl.map((row, i) => `${x(i).toFixed(1)},${y(row[p]).toFixed(1)}`).join(" ");
      return `<g class="ln${p === ui.me ? " me" : ""}" data-p="${p}" style="--c:${ui.colorOf(p)}"><polyline points="${pts}"/>${
        live ? `<polyline class="live" points="${tl.slice(-2).map((row, k) => `${x(tl.length - 2 + k).toFixed(1)},${y(row[p]).toFixed(1)}`).join(" ")}"/>` : ""
      }${tl.map((row, i) => `<circle cx="${x(i)}" cy="${y(row[p])}" r="4"/>`).join("")}</g>`;
    })
    .join("");
  // Noms en bout de courbe, écartés pour ne pas se chevaucher.
  const last = tl.at(-1);
  const ends = [...Array(n).keys()].map((p) => ({ p, y: y(last[p]) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
  const overflow = ends.length ? ends.at(-1).y - (m.t + ih) : 0;
  if (overflow > 0) for (const e of ends) e.y -= overflow;
  const names = ends
    .map(
      (e) =>
        `<g class="end" data-p="${e.p}" style="--c:${ui.colorOf(e.p)}"><rect x="${x(tl.length - 1) + 12}" y="${e.y - 4}" width="8" height="8"/><text x="${x(tl.length - 1) + 26}" y="${e.y + 4}">${ui.esc(
          ui.nameOf(e.p)
        )} · ${last[e.p]}</text></g>`
    )
    .join("");
  const half = iw / (tl.length - 1) / 2;
  const hits = tl
    .map((_, i) => `<rect class="hit" data-i="${i}" x="${Math.max(m.l, x(i) - half)}" y="${m.t}" width="${Math.min(x(i) + half, m.l + iw) - Math.max(m.l, x(i) - half)}" height="${ih}"/>`)
    .join("");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" class="lc" role="img" aria-label="Score cumulé de chaque joueur après chaque manche">
      ${grid.join("")}
      <line x1="${m.l}" x2="${m.l + iw}" y1="${y(T)}" y2="${y(T)}" class="target"/><text x="${m.l + 6}" y="${y(T) - 6}" class="ax">fin à ${T}</text>
      ${labels.join("")}
      <line class="cross" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" visibility="hidden"/>
      ${lines}${names}${hits}
    </svg>`;
  wireRace(box, st, ui);
}

function wireRace(box, st, ui) {
  const tl = st.game.timeline;
  const svg = box.querySelector("svg");
  const cross = svg.querySelector(".cross");
  const tip = document.getElementById("tip");
  const hide = () => {
    cross.setAttribute("visibility", "hidden");
    tip.hidden = true;
    svg.querySelectorAll("circle.on").forEach((c) => c.classList.remove("on"));
  };
  svg.querySelectorAll(".hit").forEach((h) => {
    h.addEventListener("pointermove", (e) => {
      const i = +h.dataset.i;
      const cx = svg.querySelector(`.ln circle:nth-of-type(${i + 1})`).getAttribute("cx");
      cross.setAttribute("x1", cx);
      cross.setAttribute("x2", cx);
      cross.setAttribute("visibility", "visible");
      svg.querySelectorAll("circle.on").forEach((c) => c.classList.remove("on"));
      svg.querySelectorAll(`.ln circle:nth-of-type(${i + 1})`).forEach((c) => c.classList.add("on"));
      const row = tl[i];
      const prev = i > 0 ? tl[i - 1] : null;
      const r = st.rounds[i - 1];
      tip.innerHTML = `<p class="cap">${i === 0 ? "Départ" : `Après la manche ${r.round}${r.done ? "" : " (en cours)"}`}</p>${row
        .map((v, p) => ({ v, p }))
        .sort((a, b) => a.v - b.v)
        .map(({ v, p }) => `<div style="--c:${ui.colorOf(p)}"><i></i><span>${ui.esc(ui.nameOf(p))}</span><b class="mono">${v}</b>${prev ? `<small class="mono">+${v - prev[p]}</small>` : ""}</div>`)
        .join("")}`;
      tip.hidden = false;
      const pad = 14;
      // Pixels d'écran → pixels CSS : la page est zoomée (--zoom, tirage.css).
      const z = parseFloat(getComputedStyle(document.documentElement).zoom) || 1;
      const [x, y, vw, vh] = [e.clientX / z, e.clientY / z, innerWidth / z, innerHeight / z];
      let left = x + pad;
      if (left + tip.offsetWidth > vw - 8) left = x - tip.offsetWidth - pad;
      tip.style.left = `${Math.max(8, left)}px`;
      tip.style.top = `${Math.min(vh - tip.offsetHeight - 8, Math.max(8, y - tip.offsetHeight / 2))}px`;
    });
    h.addEventListener("pointerleave", hide);
  });
}

// --- Interactions : survol = mise en avant, clic = dépliage ------------------------------------------
function wire(root, rerender) {
  const focus = (p) => {
    const on = p ?? view.open;
    root.classList.toggle("focus", on !== null);
    root.querySelectorAll("[data-p]").forEach((el) => el.classList.toggle("hl", on !== null && +el.dataset.p === on));
  };
  focus(null);
  root.querySelectorAll("[data-p]").forEach((el) => {
    el.addEventListener("pointerenter", () => focus(+el.dataset.p));
    el.addEventListener("pointerleave", () => focus(null));
  });
  root.querySelectorAll(".who").forEach((b) => {
    b.addEventListener("focus", () => focus(+b.dataset.open));
    b.addEventListener("blur", () => focus(null));
  });
  const keep = (sel) => requestAnimationFrame(() => root.querySelector(sel)?.focus());
  root.querySelectorAll("[data-open]").forEach((b) =>
    b.addEventListener("click", () => {
      const p = +b.dataset.open;
      view.open = view.open === p ? null : p;
      rerender();
      keep(`[data-open="${p}"]`);
    })
  );
  root.querySelectorAll("[data-toggle]").forEach((b) =>
    b.addEventListener("click", () => {
      const k = b.dataset.toggle;
      view[k] = !view[k];
      rerender();
      keep(`[data-toggle="${k}"]`);
    })
  );
}
