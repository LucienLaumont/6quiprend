// Tirage · laboratoire, page Entraînements.
// À gauche la liste des entraînements (ouvrir, cocher pour superposer) ; à droite l'entraînement ouvert
// (d'abord son meilleur score et sa progression, puis quelques faits et alertes), les courbes détaillées des
// entraînements cochés, et leurs réglages côte à côte.
// Trois générations de journaux coexistent : log.csv (têtes par manche), metrics.jsonl « têtes » (eval) et
// metrics.jsonl « victoire » (eval_games) ; on lit chacune avec la mesure qu'elle contient.

import { $, esc, COLORS, MODES, num, pct, signed, compact, duration, HEAD, lineChart, barChart, hoverFocus, setFocus } from "/static/dash.js";

const POLL_MS = 3000;
const LIST_MS = 15000;
const MAX_CMP = 4;
const STATUS = { running: "En cours", done: "Terminé", stopped: "Arrêté", stale: "Sans nouvelles" };

const state = {
  runs: [], // /api/runs
  data: new Map(), // nom → { rows, next }
  colors: new Map(),
  focus: null,
  cmp: [], // entraînements superposés (le premier est l'entraînement ouvert)
  tab: "results",
  x: "iteration",
  cfgAll: false,
  reports: [],
};

// --- Lecture des journaux ---------------------------------------------------------------------------
const infoOf = (name) => state.runs.find((r) => r.name === name) || {};
const rowsOf = (name) => state.data.get(name)?.rows || [];
const colorOf = (name) => state.colors.get(name) || COLORS[8];
const isWin = (name) => infoOf(name).objective === "win" || rowsOf(name).some((r) => r.eval_games || "train_win" in r);
const mean = (xs) => {
  const v = xs.filter(Number.isFinite);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
};
const evalWin = (r, m) => r.eval_games?.[m]?.win;
const evalHeads = (r, m) => r.eval_games?.[m]?.heads_per_round ?? r.eval?.[m]?.rl ?? (m === "reduced" ? r.eval_reduced : r.eval_full);
const headsAvg = (r) => mean([evalHeads(r, "reduced"), evalHeads(r, "full")]);
const winAvg = (r) => r.eval_win ?? mean([evalWin(r, "reduced"), evalWin(r, "full")]);

function summary(name) {
  const rows = rowsOf(name);
  const win = isWin(name);
  const last = rows.at(-1) || {};
  const score = win ? winAvg : headsAvg;
  const evals = rows.filter((r) => Number.isFinite(score(r)));
  const trained = evals.filter((r) => !r.baseline); // le point de départ (itération 0) n'est pas un candidat
  let best = null;
  for (const r of trained) if (!best || (win ? score(r) > score(best) : score(r) < score(best))) best = r;
  return { win, last, evals, best, lastEval: evals.at(-1), spark: evals.map(score), score };
}
function bestText(name, r, html = true) {
  if (!r) return "—";
  const sl = html ? `<span class="sl">·</span>` : " · ";
  if (isWin(name)) return `${num(evalWin(r, "reduced") * 100, 0)}${sl}${num(evalWin(r, "full") * 100, 0)}${html ? "<small>%</small>" : " %"}`;
  const f = evalHeads(r, "full");
  return Number.isFinite(f) ? `${num(evalHeads(r, "reduced"), 1)}${sl}${num(f, 1)}` : num(headsAvg(r), 2);
}

const frDate = (s) => {
  const m = /^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})/.exec(s || "");
  return m ? `${m[3]}/${m[2]} à ${m[4]}:${m[5]}` : s;
};

// --- La liste ---------------------------------------------------------------------------------------
// Une ligne par entraînement : la case pour comparer, le nom, l'état, et un seul chiffre (le meilleur score).
function renderRail() {
  const groups = [
    { title: "Gagner la partie", unit: "% R · C", full: "Meilleures victoires, réduit · complet", runs: state.runs.filter((r) => isWin(r.name)) },
    { title: "Moins de têtes", unit: "têtes R · C", full: "Meilleures têtes par manche, réduit · complet (plus bas, c'est mieux)", runs: state.runs.filter((r) => !isWin(r.name)) },
  ].filter((g) => g.runs.length);
  $("run-list").innerHTML = groups
    .map(
      (g) =>
        `<p class="rail-group" title="${g.full}"><span class="cap">${g.title}</span><span class="cap">${g.unit}</span></p>` +
        g.runs
          .map((r) => {
            const s = summary(r.name);
            const on = state.cmp.includes(r.name);
            return `<div class="run hl-row${r.name === state.focus ? " focus" : ""}" data-key="${esc(r.name)}" data-name="${esc(r.name)}" style="--c:${colorOf(r.name)}">
              <button class="run-pick" type="button" aria-pressed="${on}" aria-label="Comparer ${esc(r.name)}" title="Comparer ses courbes"></button>
              <button class="run-open" type="button" aria-current="${r.name === state.focus}">
                <b>${esc(r.name)}</b>
                <span class="run-sub"><span class="st ${r.status}">${STATUS[r.status] || r.status}</span>${s.last.iteration ? `<span>${s.last.iteration} it.</span>` : ""}</span>
              </button>
              <span class="run-best">${s.best ? bestText(r.name, s.best) + (s.win ? "" : HEAD) : "—"}</span>
            </div>`;
          })
          .join("")
    )
    .join("");
}

function open(name) {
  state.focus = name;
  state.cmp = [name, ...state.cmp.filter((n) => n !== name)].slice(0, MAX_CMP);
  renderAll();
}
function toggle(name) {
  if (state.cmp.includes(name)) {
    if (state.cmp.length === 1) return;
    state.cmp = state.cmp.filter((n) => n !== name);
    if (state.focus === name) state.focus = state.cmp[0];
  } else {
    state.cmp = [...state.cmp, name];
    if (state.cmp.length > MAX_CMP) state.cmp.splice(1, 1); // on garde l'entraînement ouvert, on retire le plus ancien
  }
  renderAll();
}

// --- L'entraînement ouvert ----------------------------------------------------------------------------
const chanceOf = (names) => names.map((n) => rowsOf(n).find((r) => r.eval_games)?.eval_games.reduced.chance).find(Number.isFinite) ?? 0.25;
/** La mesure principale d'un entraînement : victoires (objectif « gagner ») ou têtes par manche. */
const mainOf = (win) => (win ? evalWin : evalHeads);

function renderFocus() {
  const name = state.focus;
  const info = infoOf(name);
  const s = summary(name);
  const last = s.last;
  const args = info.args || {};
  $("focus").style.setProperty("--c", colorOf(name));
  $("f-title").innerHTML = `<i></i>${esc(name)} <span class="st ${info.status}">${STATUS[info.status] || info.status || ""}</span>`;
  const init = args.init ? args.init.split("/").slice(-2, -1)[0] : null;
  const ago = info.status === "running" && Number.isFinite(info.updated) ? duration(Date.now() / 1000 - info.updated) : null;
  $("f-meta").innerHTML = [
    `<span>${s.win ? "Gagner la partie" : "Moins de têtes par manche"}</span>`,
    init ? `<span>depuis ${state.data.has(init) ? `<a href="?run=${encodeURIComponent(init)}" data-open="${esc(init)}">${esc(init)}</a>` : esc(init)}</span>` : `<span>depuis zéro</span>`,
    info.started ? `<span>lancé le ${esc(frDate(info.started))}</span>` : null,
    ago ? `<span>mis à jour il y a ${ago}</span>` : null,
  ]
    .filter(Boolean)
    .join("");
  const duels = state.reports.filter((r) => [r.candidate, r.baseline].some((p) => p && p.includes(`checkpoints/${name}/`)));
  $("f-links").innerHTML = duels.length
    ? `<a class="btn small" href="/evaluation?player=${encodeURIComponent(`rl:checkpoints/${name}/best.pt`)}">${duels.length > 1 ? `Voir ses ${duels.length} duels` : "Voir son duel"} →</a>`
    : "";

  // Le meilleur modèle, et ce qu'il a gagné depuis la première évaluation
  const val = mainOf(s.win);
  const first = s.evals[0];
  const ref = first && first !== s.best ? first : null;
  const ms = s.best ? ["reduced", "full"].filter((m) => Number.isFinite(val(s.best, m))) : [];
  const big = (v) => (s.win ? `${num(v * 100, 0)}<small>%</small>` : `${num(v, 1)}${HEAD}`);
  const delta = (m) => {
    const raw = ref ? val(s.best, m) - val(ref, m) : NaN;
    if (!Number.isFinite(raw)) return "";
    const d = s.win ? Math.round(raw * 100) / 100 : Math.round(raw * 10) / 10; // arrondi d'affichage : pas de « −0,0 »
    const good = s.win ? d > 0 : d < 0;
    if (d === 0) return `<span class="dl">±0</span>`;
    return `<span class="dl ${good ? "up" : "down"}">${s.win ? `${signed(d * 100, 0)} pts` : signed(d, 1)}</span>`;
  };
  $("f-score").innerHTML = ms.length
    ? `<p class="cap">Meilleur modèle · it. ${s.best.iteration}</p>
       <div class="bm-v">${ms.map((m) => `<div><span class="cap">${MODES[m]}</span><b>${big(val(s.best, m))}</b>${delta(m)}</div>`).join("")}</div>
       <p class="bm-sub">${s.win ? `Victoires contre 3 Compteurs (hasard : ${pct(chanceOf([name]))}).` : "Têtes par manche contre 3 Compteurs, plus bas c'est mieux."}${ref ? ` Sous chaque score, l'écart depuis ${ref.baseline ? "le départ" : `l'itération ${ref.iteration}`}.` : ""}</p>`
    : `<p class="cap">Meilleur modèle</p><p class="bm-sub">Pas encore évalué.</p>`;
  renderHero();

  // Le reste en une ligne
  const rows = rowsOf(name);
  const planned = args.iterations;
  const dps = mean(rows.slice(-10).map((r) => r.decisions_per_second));
  const eta = info.status === "running" && planned && last.iteration ? ((planned - last.iteration) * last.seconds) / last.iteration : NaN;
  const facts = [
    ["Itérations", `${num(last.iteration ?? 0, 0)}${planned ? `<small> / ${planned}</small>` : ""}`, planned ? `<span class="bar-p"><i style="width:${Math.min(100, (100 * (last.iteration || 0)) / planned)}%"></i></span>` : ""],
    ["Durée", `${duration(last.seconds)}${Number.isFinite(eta) ? `<small> · reste ${duration(eta)}</small>` : ""}`],
    ["Décisions", compact(last.samples)],
    Number.isFinite(dps) && ["Vitesse", `${num(dps, 0)}<small> / s</small>`],
  ].filter(Boolean);
  $("f-facts").innerHTML = facts.map(([k, v, x]) => `<div><dt class="cap">${k}</dt><dd>${v}</dd>${x || ""}</div>`).join("");
  const warns = alerts(name);
  $("f-alerts").innerHTML = (warns.length ? warns : [["ok", "✓", "Rien d'anormal dans l'apprentissage."]])
    .map(([cls, ic, text]) => `<li class="${cls}"><span class="ic">${ic}</span><span>${text}</span></li>`)
    .join("");
  $("f-note").hidden = !info.note;
  $("f-note").innerHTML = info.note ? `<span class="cap">Note</span>${esc(info.note)}` : "";
}

/** Les deux courbes de la mesure principale (réduit, complet), pour tous les entraînements cochés qui l'ont. */
function renderHero() {
  const win = isWin(state.focus);
  const f = mainOf(win);
  const runs = state.cmp.filter((n) => !win || isWin(n));
  const pts = (n, m) => rowsOf(n).map((r) => [r.iteration, f(r, m)]).filter((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]));
  const ms = ["reduced", "full"].filter((m) => runs.some((n) => pts(n, m).length));
  const chance = chanceOf(runs);
  const all = ms.flatMap((m) => runs.flatMap((n) => pts(n, m).map((p) => p[1]))).concat(win ? [chance, 0] : []);
  $("f-charts").innerHTML = ms.map((m) => `<figure class="sc"><figcaption class="cap">${win ? "Victoires" : "Têtes par manche"} · ${MODES[m]}</figcaption><div id="h-${m}"></div></figure>`).join("");
  $("f-charts").dataset.n = ms.length;
  // Les courbes prennent toute la hauteur du bloc « meilleur modèle » à côté (pas de vide sous elles)
  const stacked = $("f-score").offsetTop !== $("f-charts").offsetTop;
  const height = stacked ? 180 : Math.max(170, $("f-score").offsetHeight - 62);
  for (const m of ms)
    lineChart($(`h-${m}`), {
      series: runs.map((n) => ({ key: n, color: colorOf(n), label: n, points: pts(n, m) })),
      height,
      xName: "itération",
      xFormat: (v) => num(v, 0),
      yFormat: win ? (v) => pct(v) : (v) => num(v, 1),
      refs: win ? [{ y: chance, label: "hasard" }] : [],
      yMin: Math.min(...all), // même échelle pour les deux modes
      yMax: Math.max(...all),
      lowerBetter: !win,
    });
}

// Ce qui mérite qu'on s'arrête : des alertes seulement (les courbes détaillées montrent le reste).
function alerts(name) {
  const rows = rowsOf(name);
  if (rows.length < 5) return [["info", "i", "Pas encore assez d'itérations pour juger."]];
  const out = [];
  const recent = rows.slice(-10);
  const m = (key) => mean(recent.map((r) => r[key]));
  const kl = m("kl");
  if (kl > 0.03) out.push(["warn", "!", `KL élevé (${num(kl, 3)}) : mises à jour brutales, essayer un <code>--lr</code> plus faible.`]);
  else if (kl < 0.002) out.push(["warn", "!", `KL très faible (${num(kl, 4)}) : la politique ne bouge presque plus.`]);
  const ev = m("explained_variance");
  if (ev < 0.2) out.push(["warn", "!", `La tête valeur n'explique que ${Math.round(ev * 100)} % du résultat : baisser <code>--lam</code> ou augmenter <code>--games</code>.`]);
  const ent = m("entropy");
  if (ent < 0.15) out.push(["warn", "!", `Entropie très basse (${num(ent, 2)}) : l'IA n'explore presque plus.`]);
  const s = summary(name);
  if (s.evals.length >= 4 && s.best) {
    const since = s.evals.length - 1 - s.evals.indexOf(s.best);
    if (since >= 5) out.push(["warn", "!", `Aucun nouveau record depuis ${since} évaluations : plateau probable.`]);
  }
  return out;
}

// --- Courbes détaillées ---------------------------------------------------------------------------------
const TABS = [
  { id: "results", label: "Résultats" },
  { id: "game", label: "Jeu" },
  { id: "learn", label: "Apprentissage" },
  { id: "speed", label: "Vitesse" },
];
const xOf = (r) => (state.x === "samples" ? r.samples : r.iteration);
function ma(points, n = 10) {
  let sum = 0;
  return points.map((p, i) => {
    sum += p[1];
    if (i >= n) sum -= points[i - n][1];
    return [p[0], sum / Math.min(i + 1, n)];
  });
}
const pick = (name, f) =>
  rowsOf(name)
    .map((r) => [xOf(r), f(r)])
    .filter((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]));

/** Une série par entraînement coché (et par mode si `perMode` : trait plein en réduit, pointillés en complet). */
function seriesFor(runs, f, { perMode = false, smooth = false } = {}) {
  const out = [];
  for (const name of runs) {
    if (perMode)
      for (const m of ["reduced", "full"]) {
        const p = pick(name, (r) => f(r, m));
        out.push({ key: name, color: colorOf(name), label: `${name} · ${MODES[m]}`, points: p, dash: m === "full" ? "5 4" : null });
      }
    else {
      const p = pick(name, f);
      if (smooth && runs.length === 1) out.push({ key: name, color: colorOf(name), label: `${name} · brut`, points: p, faint: true, markers: false, hideInTip: true });
      out.push({ key: name, color: colorOf(name), label: name, points: smooth ? ma(p) : p, markers: smooth ? false : undefined });
    }
  }
  return out;
}
const pair = (runs, a, b) =>
  runs.flatMap((name) => [
    { key: name, color: colorOf(name), label: `${name} · ${a[1]}`, points: ma(pick(name, (r) => r[a[0]])), markers: false },
    { key: name, color: colorOf(name), label: `${name} · ${b[1]}`, points: ma(pick(name, (r) => r[b[0]])), markers: false, dash: "5 4" },
  ]);

function chartSpecs() {
  const runs = state.cmp;
  const win = runs.filter(isWin);
  const heads = runs.filter((n) => !isWin(n));
  const focusWin = isWin(state.focus); // sa mesure principale est déjà en haut : on ne la répète pas
  const xName = state.x === "samples" ? "décisions" : "itération";
  const base = { xName, xFormat: state.x === "samples" ? compact : (v) => num(v, 0) };
  const chance = chanceOf(win);
  const f2 = (v) => num(v, 2);
  const specs = {
    results: [
      !focusWin && win.length && { title: "Victoires contre 3 Compteurs", sub: "En évaluation, sur les mêmes donnes à chaque fois.", modes: true, series: seriesFor(win, evalWin, { perMode: true }), opts: { yFormat: (v) => pct(v), refs: [{ y: chance, label: "hasard" }], yMin: 0 } },
      focusWin && { title: "Têtes par manche en évaluation", sub: "Contre 3 Compteurs. Plus bas, c'est mieux.", modes: true, series: seriesFor(runs, evalHeads, { perMode: true }), opts: { yFormat: f2, lowerBetter: true } },
      win.length && { title: "Écart de score en fin de partie", sub: "IA moins moyenne des Compteurs. Sous 0, l'IA finit devant.", modes: true, series: seriesFor(win, (r, m) => r.eval_games?.[m]?.score_gap, { perMode: true }), opts: { yFormat: (v) => signed(v, 0), refs: [{ y: 0, label: "à égalité" }], lowerBetter: true } },
      heads.length && {
        title: "Écart de têtes avec les Compteurs",
        sub: "Par manche. Sous 0, l'IA fait mieux.",
        modes: true,
        // anciens journaux : seulement la moyenne des deux modes
        series: [
          ...seriesFor(heads.filter((n) => rowsOf(n).some((r) => r.eval)), (r, m) => r.eval?.[m]?.gap, { perMode: true }),
          ...heads.filter((n) => !rowsOf(n).some((r) => r.eval)).map((n) => ({ key: n, color: colorOf(n), label: `${n} · moyenne des modes`, points: pick(n, (r) => r.eval_gap), dash: "2 3" })),
        ],
        opts: { yFormat: (v) => signed(v, 1), refs: [{ y: 0, label: "niveau des Compteurs" }], lowerBetter: true },
      },
      win.length && { title: "Victoires pendant l'entraînement", sub: "Contre un mélange d'adversaires, moyenne sur 10 it.", series: seriesFor(win, (r) => r.train_win, { smooth: true }), opts: { yFormat: (v) => pct(v), yMin: 0 } },
    ],
    game: [
      { title: "Têtes par manche (entraînement)", sub: "Pendant les parties d'entraînement, moyenne sur 10 it.", series: seriesFor(runs, (r) => r.train_penalty, { smooth: true }), opts: { yFormat: f2, lowerBetter: true } },
      { title: "D'où viennent les têtes", sub: "Plein : 6e carte. Pointillés : carte trop basse.", series: pair(runs, ["penalty_sixth", "6e carte"], ["penalty_lowest", "trop basse"]), opts: { yFormat: f2, yMin: 0, lowerBetter: true } },
      { title: "Têtes par tour", sub: "Tours 1 à 10 de la manche, sur les 10 dernières it.", bars: true },
      { title: "Rangées ramassées par manche", sub: "Plein : 6e carte. Pointillés : carte trop basse.", series: pair(runs, ["takes_sixth", "6e carte"], ["takes_lowest", "trop basse"]), opts: { yFormat: f2, yMin: 0, lowerBetter: true } },
    ],
    learn: [
      { title: "Entropie", sub: "L'exploration. Une chute trop rapide fige l'IA.", series: seriesFor(runs, (r) => r.entropy), opts: { yFormat: f2, yMin: 0 } },
      { title: "KL", sub: "Ampleur des mises à jour. Quasi nulle : l'IA n'apprend plus.", series: seriesFor(runs, (r) => r.kl), opts: { yFormat: (v) => num(v, 3), yMin: 0, refs: [{ y: 0.045, label: "arrêt anticipé" }] } },
      { title: "Erreur de la tête valeur", sub: "Écart entre résultat prédit et résultat obtenu.", series: seriesFor(runs, (r) => r.value_loss), opts: { yFormat: (v) => num(v, 2), yMin: 0, lowerBetter: true } },
      { title: "Variance expliquée", sub: "Part du résultat que la valeur anticipe (1 = parfait).", series: seriesFor(runs, (r) => r.explained_variance), opts: { yFormat: f2, refs: [{ y: 0 }] } },
      { title: "Coups écrêtés", sub: "Part des décisions bornées par PPO.", series: seriesFor(runs, (r) => r.clipfrac), opts: { yFormat: (v) => pct(v), yMin: 0 } },
      { title: "Taux d'apprentissage", sub: "Décroît au fil de l'entraînement.", series: seriesFor(runs, (r) => r.lr), opts: { yFormat: (v) => v.toExponential(1).replace(".", ","), yMin: 0 } },
    ],
    speed: [
      { title: "Décisions par seconde", sub: "Vitesse de collecte des parties.", series: seriesFor(runs, (r) => r.decisions_per_second, { smooth: true }), opts: { yFormat: (v) => num(v, 0), yMin: 0 } },
      { title: "Temps par itération", sub: "Plein : parties. Pointillés : mise à jour du réseau.", series: pair(runs, ["rollout_seconds", "parties"], ["update_seconds", "mise à jour"]), opts: { yFormat: (v) => `${num(v, 0)} s`, yMin: 0, lowerBetter: true } },
      {
        title: "Décisions apprises",
        sub: "En abscisse, les minutes depuis le lancement.",
        series: runs.map((name) => ({ key: name, color: colorOf(name), label: name, markers: false, points: rowsOf(name).filter((r) => Number.isFinite(r.seconds) && Number.isFinite(r.samples)).map((r) => [r.seconds / 60, r.samples]) })),
        opts: { yFormat: compact, yMin: 0, xName: "minute", xFormat: (v) => num(v, 0) },
      },
    ],
  };
  return specs[state.tab].filter(Boolean).map((s) => ({ ...s, opts: { ...base, ...s.opts } }));
}

function renderCharts() {
  $("tabs").innerHTML = TABS.map((t) => `<button type="button" role="tab" data-tab="${t.id}" aria-selected="${t.id === state.tab}">${t.label}</button>`).join("");
  const specs = chartSpecs().filter((s) => s.bars || s.series.some((x) => x.points.length));
  const box = $("charts");
  box.innerHTML = specs.length
    ? specs.map((s, i) => `<figure class="cc"><figcaption><h3>${s.title}</h3><span class="note">${s.sub}</span></figcaption><div class="cbox" id="c-${i}"></div></figure>`).join("")
    : `<p class="chart-empty">Ces mesures n'existent pas dans les journaux des entraînements cochés.</p>`;
  specs.forEach((s, i) => {
    if (s.bars) {
      const series = state.cmp.map((name) => {
        const turns = rowsOf(name).slice(-10).map((r) => r.penalty_by_turn).filter(Array.isArray);
        return { key: name, color: colorOf(name), label: name, values: turns.length ? turns[0].map((_, t) => mean(turns.map((x) => x[t]))) : [] };
      });
      barChart($(`c-${i}`), { categories: Array.from({ length: 10 }, (_, t) => String(t + 1)), series, xName: "tour", yFormat: (v) => num(v, 2), empty: "Pas mesuré pour ces entraînements." });
    } else lineChart($(`c-${i}`), { series: s.series, ...s.opts });
  });
  // Les couleurs sont dans la liste ; ici seulement le code des traits, quand l'onglet en a besoin
  $("legend").innerHTML = specs.some((s) => s.modes) ? `<span style="--c:var(--ink2)"><i></i>réduit</span><span style="--c:var(--ink2)"><i class="dash"></i>complet</span>` : "";
}

// --- Réglages -----------------------------------------------------------------------------------------
const ARGS = [
  ["episode", "Épisode", (v) => ({ game: "partie complète", round: "manche" })[v] || v],
  ["reward", "Récompense"],
  ["win_bonus", "Bonus de victoire"],
  ["target", "Score cible"],
  ["iterations", "Itérations prévues"],
  ["games", "Parties par itération"],
  ["players", "Joueurs", (v) => [].concat(v).join(", ")],
  ["modes", "Modes", (v) => [].concat(v).map((m) => MODES[m] || m).join(", ")],
  ["self_play_prob", "Part d'auto-jeu", (v) => pct(v)],
  ["init", "Départ", (v) => (v ? v.split("/").slice(-2, -1)[0] : "de zéro")],
  ["hidden", "Taille du réseau"],
  ["lr", "Taux d'apprentissage", (v) => String(v).replace(".", ",")],
  ["ent_coef", "Coef. d'entropie", (v) => String(v).replace(".", ",")],
  ["epochs", "Passes par itération"],
  ["minibatch", "Mini-lot"],
  ["lam", "λ (GAE)", (v) => String(v).replace(".", ",")],
  ["gamma", "γ", (v) => String(v).replace(".", ",")],
  ["value_warmup", "Échauffement de la valeur"],
  ["snapshot_every", "Instantané toutes les"],
  ["max_snapshots", "Instantanés gardés"],
  ["eval_every", "Évaluation toutes les"],
  ["eval_rounds", "Manches d'évaluation"],
  ["eval_deals", "Donnes d'évaluation"],
  ["seed", "Graine"],
  ["device", "Calcul"],
];
function renderConfig() {
  const runs = state.cmp;
  const val = (name, [key, , f]) => {
    const v = infoOf(name).args?.[key];
    return v === undefined || v === null ? (key === "init" && Object.keys(infoOf(name).args || {}).length ? "de zéro" : "—") : f ? f(v) : String(v);
  };
  const known = ARGS.filter((a) => runs.some((n) => infoOf(n).args?.[a[0]] !== undefined));
  $("cfg-all").hidden = runs.length < 2;
  if (!known.length) {
    $("cfg-body").innerHTML = `<p class="note">Réglages non enregistrés pour ${runs.length > 1 ? "ces entraînements" : "cet entraînement"} (ancien format de journal).</p>`;
    return;
  }
  if (runs.length === 1) {
    $("cfg-body").innerHTML = `<div class="cfg-grid">${known.map((a) => `<div><span>${a[1]}</span><b>${esc(val(runs[0], a))}</b></div>`).join("")}</div>`;
    return;
  }
  const rows = known
    .map((a) => ({ a, vals: runs.map((n) => val(n, a)) }))
    .map((r) => ({ ...r, diff: new Set(r.vals).size > 1 }))
    .filter((r) => state.cfgAll || r.diff);
  $("cfg-body").innerHTML = rows.length
    ? `<div class="tbl-wrap"><table class="tbl cfg"><thead><tr><th>Réglage</th>${runs.map((n) => `<th class="hl-row" data-key="${esc(n)}" style="color:${colorOf(n)}">${esc(n)}</th>`).join("")}</tr></thead><tbody>${rows
        .map((r) => `<tr><td class="k">${r.a[1]}</td>${r.vals.map((v) => `<td class="${r.diff ? "diff" : ""}">${esc(v)}</td>`).join("")}</tr>`)
        .join("")}</tbody></table></div>`
    : `<p class="note">Mêmes réglages pour tous les entraînements cochés.</p>`;
}

// --- Données brutes -------------------------------------------------------------------------------------
function renderRaw() {
  if (!$("raw").open) return;
  const rows = rowsOf(state.focus).slice(-30).reverse();
  const cols = [
    ["iteration", "It.", 0],
    ["train_penalty", "Têtes", 2],
    ["penalty_sixth", "6e carte", 2],
    ["penalty_lowest", "Trop basse", 2],
    ["train_win", "Vict. jeu", 3],
    ["eval_win", "Vict. éval", 3],
    ["eval_gap", "Écart éval", 2],
    ["entropy", "Entropie", 3],
    ["kl", "KL", 4],
    ["value_loss", "Err. valeur", 3],
    ["explained_variance", "Var. expl.", 2],
    ["decisions_per_second", "Déc./s", 0],
  ].filter(([k]) => rows.some((r) => typeof r[k] === "number"));
  $("raw-body").innerHTML = `<table class="tbl"><thead><tr>${cols.map((c) => `<th>${c[1]}</th>`).join("")}</tr></thead><tbody>${rows
    .map((r) => `<tr>${cols.map(([k, , d]) => `<td>${typeof r[k] === "number" ? num(r[k], d) : "—"}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>`;
}

function renderAll() {
  history.replaceState(null, "", `?run=${encodeURIComponent(state.focus)}${state.cmp.length > 1 ? `&cmp=${state.cmp.slice(1).map(encodeURIComponent).join(",")}` : ""}`);
  renderRail();
  renderFocus();
  renderCharts();
  renderConfig();
  renderRaw();
}

// --- Chargement et suivi en direct ------------------------------------------------------------------------
async function fetchRows(name) {
  const d = state.data.get(name) || { rows: [], next: 0 };
  const res = await fetch(`/api/runs/${encodeURIComponent(name)}/metrics?since=${d.next}`);
  if (!res.ok) return false;
  const data = await res.json();
  if (data.next < d.next) {
    state.data.delete(name); // journal réécrit (relancé sous le même nom)
    return fetchRows(name);
  }
  const changed = data.rows.length > 0 || !state.data.has(name);
  state.data.set(name, { rows: d.rows.concat(data.rows), next: data.next });
  return changed;
}
async function loadRuns() {
  const { runs } = await fetch("/api/runs").then((r) => r.json());
  state.runs = runs;
  for (const r of runs) if (!state.colors.has(r.name)) state.colors.set(r.name, COLORS[state.colors.size % COLORS.length]);
  await Promise.all(runs.filter((r) => !state.data.has(r.name)).map((r) => fetchRows(r.name)));
  return runs;
}

/** Choix de départ : l'entraînement demandé, sinon celui en cours, sinon le plus récent ; avec ses frères (même départ). */
function initialSelection() {
  const q = new URLSearchParams(location.search);
  const has = (n) => state.data.has(n);
  const focus = [q.get("run")].find(has) || state.runs.find((r) => r.status === "running")?.name || state.runs[0].name;
  let cmp = (q.get("cmp") || "").split(",").filter(has);
  if (!q.has("cmp")) {
    const init = infoOf(focus).args?.init;
    cmp = init ? state.runs.filter((r) => r.name !== focus && r.args?.init === init && isWin(r.name) === isWin(focus)).map((r) => r.name) : [];
  }
  state.focus = focus;
  state.cmp = [focus, ...cmp.filter((n) => n !== focus)].slice(0, MAX_CMP);
}

async function poll() {
  const live = state.runs.filter((r) => r.status === "running").map((r) => r.name);
  if (!live.length) return;
  const changed = (await Promise.all(live.map(fetchRows))).some(Boolean);
  if (changed) {
    const { runs } = await fetch("/api/runs").then((r) => r.json());
    state.runs = runs;
    renderAll();
  }
}

async function init() {
  let runs = [];
  try {
    runs = await loadRuns();
  } catch {
    runs = [];
  }
  $("empty").hidden = runs.length > 0;
  $("content").hidden = runs.length === 0;
  if (!runs.length) return;
  try {
    state.reports = (await fetch("/api/reports").then((r) => r.json())).reports || [];
  } catch {
    state.reports = [];
  }
  initialSelection();
  renderAll();

  $("run-list").addEventListener("click", (e) => {
    const row = e.target.closest(".run");
    if (!row) return;
    if (e.target.closest(".run-pick")) toggle(row.dataset.name);
    else open(row.dataset.name);
  });
  $("f-meta").addEventListener("click", (e) => {
    const a = e.target.closest("[data-open]");
    if (!a) return;
    e.preventDefault();
    open(a.dataset.open);
  });
  $("tabs").addEventListener("click", (e) => {
    const b = e.target.closest("[data-tab]");
    if (!b || b.dataset.tab === state.tab) return;
    state.tab = b.dataset.tab;
    renderCharts();
  });
  for (const [id, key, after] of [["x-axis", "x", renderCharts], ["cfg-all", "cfgAll", renderConfig]])
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]");
      if (!b) return;
      state[key] = key === "cfgAll" ? b.dataset.v === "all" : b.dataset.v;
      $(id).querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
      after();
    });
  $("raw").addEventListener("toggle", renderRaw);
  for (const id of ["run-list", "cfg-body"]) hoverFocus($(id));
  document.addEventListener("keydown", (e) => e.key === "Escape" && setFocus(null));

  setInterval(poll, POLL_MS);
  setInterval(async () => {
    const before = state.runs.map((r) => r.name + r.status).join();
    await loadRuns();
    if (state.runs.map((r) => r.name + r.status).join() !== before) renderAll();
  }, LIST_MS);
}

init();
