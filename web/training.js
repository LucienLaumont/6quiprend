import { barChart, lineChart } from "/static/charts.js";

const POLL_MS = 3000;
const S1 = "var(--series-1)";
const S2 = "var(--series-2)";
const STATUS = {
  running: "En cours",
  done: "Terminé",
  stopped: "Interrompu",
  stale: "Plus de nouvelles (arrêté ?)",
};

const state = { run: null, rows: [], next: 0, info: null, showTable: false };
const $ = (id) => document.getElementById(id);

// --- Utilitaires -----------------------------------------------------------------

function movingAverage(points, n = 10) {
  const out = [];
  let sum = 0;
  points.forEach((p, i) => {
    sum += p[1];
    if (i >= n) sum -= points[i - n][1];
    out.push([p[0], sum / Math.min(i + 1, n)]);
  });
  return out;
}

const series = (key) => state.rows.filter((r) => typeof r[key] === "number").map((r) => [r.iteration, r[key]]);
const fmt = (d) => (v) => v.toFixed(d);
const signed = (v) => (v > 0 ? "+" : "") + v.toFixed(2);

function duration(s) {
  if (!isFinite(s)) return "—";
  s = Math.round(s);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h} h ${String(m).padStart(2, "0")}` : m ? `${m} min ${String(s % 60).padStart(2, "0")}` : `${s} s`;
}

function evalPoints() {
  const reduced = [];
  const full = [];
  const avg = [];
  for (const r of state.rows) {
    if (r.eval) {
      if (r.eval.reduced) reduced.push([r.iteration, r.eval.reduced.gap]);
      if (r.eval.full) full.push([r.iteration, r.eval.full.gap]);
    } else if (typeof r.eval_gap === "number") {
      avg.push([r.iteration, r.eval_gap]); // anciens entraînements : seulement la moyenne
    }
  }
  return { reduced, full, avg };
}

// Objectif « victoire » (parties complètes) ou « têtes par manche » (manches isolées).
const winMode = () => state.info?.objective === "win" || state.rows.some((r) => "eval_win" in r || "train_win" in r);
const pct = (v) => `${(v * 100).toFixed(1)} %`;

function evaluations() {
  const key = winMode() ? "eval_win" : "eval_gap";
  const evals = state.rows.filter((r) => typeof r[key] === "number");
  const better = (a, b) => (winMode() ? a > b : a < b);
  const best = evals.reduce((b, r) => (!b || better(r[key], b[key]) ? r : b), null);
  return { key, evals, best, last: evals[evals.length - 1], better };
}

// --- Rendu -------------------------------------------------------------------------

function renderTiles() {
  const rows = state.rows;
  const last = rows[rows.length - 1] || {};
  const total = state.info?.args?.iterations;
  const { key, last: lastEval, best: bestEval } = evaluations();
  const recent = rows.slice(-10).map((r) => r.train_penalty).filter((x) => typeof x === "number");
  const secPerIt = rows.length > 1 ? (last.seconds - rows[0].seconds) / (rows.length - 1) : NaN;
  const eta = total && state.info?.status === "running" ? secPerIt * (total - last.iteration) : NaN;
  const win = winMode();
  const chance = lastEval?.eval_games ? Object.values(lastEval.eval_games)[0].chance : 0.25;
  const ci = (r) => (r?.eval_games ? Math.max(...Object.values(r.eval_games).map((d) => d.win_ci95)) / Math.sqrt(Object.keys(r.eval_games).length) : NaN);
  const show = (r) => (!r ? "—" : win ? pct(r[key]) : signed(r[key]));
  const good = (r) => r && (win ? r[key] > chance : r[key] < 0);

  const tiles = [
    { k: "Itération", v: last.iteration ?? "—", d: total ? `sur ${total}` : "" },
    { k: "Décisions apprises", v: last.samples ? `${(last.samples / 1e6).toFixed(2)} M` : "—", d: last.decisions_per_second ? `${Math.round(last.decisions_per_second).toLocaleString("fr")} / s` : "" },
    {
      k: win ? "Victoires vs counting (dernier)" : "Écart vs counting (dernier)",
      v: show(lastEval),
      d: !lastEval ? "pas encore évalué" : win ? `± ${pct(ci(lastEval))} · hasard ${pct(chance)} · itération ${lastEval.iteration}` : `têtes/manche, itération ${lastEval.iteration}`,
      better: good(lastEval),
    },
    {
      k: win ? "Meilleur taux de victoire" : "Meilleur écart",
      v: show(bestEval),
      d: bestEval ? `itération ${bestEval.iteration} (best.pt)` : "",
      better: good(bestEval),
    },
    { k: "Têtes/manche (entraînement)", v: recent.length ? (recent.reduce((a, b) => a + b, 0) / recent.length).toFixed(2) : "—", d: "moyenne des 10 dernières itérations" },
    { k: "Temps écoulé", v: duration(last.seconds), d: isFinite(eta) ? `reste environ ${duration(eta)}` : "" },
  ];
  $("tiles").innerHTML = tiles
    .map((t) => `<div class="panel tile"><div class="k">${t.k}</div><div class="v ${t.better ? "better" : ""}">${t.v}</div><div class="d">${t.d}</div></div>`)
    .join("");
}

function renderHints() {
  const rows = state.rows;
  const hints = [];
  if (rows.length < 5) {
    hints.push(["info", "i", "Pas encore assez d'itérations pour tirer des conclusions."]);
  } else {
    const recent = rows.slice(-10);
    const mean = (key, rs = recent) => {
      const v = rs.map((r) => r[key]).filter((x) => typeof x === "number");
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
    };
    const kl = mean("kl");
    const entropy = mean("entropy");
    const target = 0.03; // PPOConfig.target_kl
    if (kl > target) hints.push(["warn", "!", `KL moyen élevé (${kl.toFixed(3)}) : mises à jour brutales. Essayer un --lr plus faible.`]);
    else if (kl < 0.002) hints.push(["warn", "!", `KL très faible (${kl.toFixed(4)}) : la politique ne bouge presque plus. Si l'écart stagne, augmenter --lr ou relancer avec plus d'itérations.`]);
    else hints.push(["ok", "✓", `Ampleur des mises à jour saine (KL ${kl.toFixed(3)}).`]);

    const ev = mean("explained_variance");
    if (Number.isFinite(ev)) {
      if (ev < 0.2) hints.push(["warn", "!", `La tête valeur n'explique que ${Math.round(ev * 100)} % du résultat : les avantages sont bruités. Baisser --lam ou augmenter --games.`]);
      else hints.push(["ok", "✓", `La tête valeur explique ${Math.round(ev * 100)} % du résultat réel.`]);
    }
    if (entropy < 0.15) hints.push(["warn", "!", `Entropie très basse (${entropy.toFixed(2)}) : l'IA joue de façon quasi déterministe et explore peu. Augmenter --ent-coef pourrait aider.`]);

    const { evals, best } = evaluations();
    if (evals.length >= 4) {
      const since = evals.length - 1 - evals.indexOf(best);
      if (since >= 5) hints.push(["warn", "!", `Pas de nouveau record depuis ${since} évaluations : plateau probable. Pistes : réseau plus large (--hidden), plus d'adversaires variés, ou baisse du --lr.`]);
      else hints.push(["ok", "✓", "L'évaluation continue de progresser."]);
      const last = evals[evals.length - 1];
      if (last.eval_games?.reduced && last.eval_games?.full) {
        const r = last.eval_games.reduced;
        const f = last.eval_games.full;
        if (Math.abs(r.win - f.win) > r.win_ci95 + f.win_ci95)
          hints.push(["info", "i", `Différence nette entre les modes : ${pct(r.win)} de victoires en mode réduit, ${pct(f.win)} en mode complet.`]);
        if (Math.max(r.win_ci95, f.win_ci95) > 0.08)
          hints.push(["info", "i", `Marge d'erreur de l'évaluation encore large (± ${pct(Math.max(r.win_ci95, f.win_ci95))}) : pour départager deux modèles, augmenter --eval-deals ou utiliser python -m evaluation.`]);
      }
      if (last.eval?.reduced && last.eval?.full) {
        const r = last.eval.reduced.gap;
        const f = last.eval.full.gap;
        if (f - r > 1) hints.push(["info", "i", `L'IA s'en sort moins bien en mode complet (${signed(f)}) qu'en mode réduit (${signed(r)}) : l'incertitude sur les cartes non distribuées est plus difficile à gérer.`]);
      }
    }

    const sixth = mean("penalty_sixth");
    const lowest = mean("penalty_lowest");
    if (isFinite(sixth) && isFinite(lowest) && sixth + lowest > 0) {
      const share = lowest / (sixth + lowest);
      hints.push(["info", "i", `${Math.round(share * 100)} % des pénalités viennent de cartes trop basses, ${Math.round((1 - share) * 100)} % de 6es cartes.`]);
    }
    const turns = recent.map((r) => r.penalty_by_turn).filter(Array.isArray);
    if (turns.length) {
      const avg = turns[0].map((_, i) => turns.reduce((a, t) => a + t[i], 0) / turns.length);
      const worst = avg.indexOf(Math.max(...avg));
      hints.push(["info", "i", `Le tour le plus coûteux est le tour ${worst + 1} (${avg[worst].toFixed(2)} têtes en moyenne).`]);
    }
  }
  $("hint-list").innerHTML = hints.map(([cls, ic, text]) => `<li class="${cls}"><span class="ic">${ic}</span><span>${text}</span></li>`).join("");
}

function renderEvalChart() {
  const win = winMode();
  document.querySelectorAll(".win-only").forEach((el) => (el.style.display = win ? "" : "none"));
  if (win) {
    $("eval-title").textContent = "Taux de victoire contre counting (évaluation)";
    $("eval-sub").textContent = "Parties complètes jusqu'au score cible, IA contre 3 counting, donnes de validation rejouées à chaque siège. Pointillés : ce qu'on obtiendrait au hasard.";
    const pts = (mode, key) =>
      state.rows.filter((r) => r.eval_games?.[mode]).map((r) => [r.iteration, r.eval_games[mode][key]]);
    const reduced = pts("reduced", "win");
    const full = pts("full", "win");
    const series = [
      { name: "Mode réduit", color: S1, points: reduced, markers: reduced.length < 40 },
      { name: "Mode complet", color: S2, points: full, markers: full.length < 40 },
    ].filter((s) => s.points.length);
    $("legend-eval").innerHTML = series.map((s) => `<span style="--c:${s.color}">${s.name}</span>`).join("");
    const first = state.rows.find((r) => r.eval_games);
    const chance = first ? Object.values(first.eval_games)[0].chance : 0.25;
    lineChart($("chart-eval"), series, {
      yFormat: (v) => `${Math.round(v * 100)} %`,
      refLines: [{ y: chance, label: "hasard" }],
      includeZero: true,
      ariaLabel: "Taux de victoire contre counting au fil des itérations",
    });
    lineChart($("chart-scoregap"), [
      { name: "Mode réduit", color: S1, points: pts("reduced", "score_gap"), markers: true },
      { name: "Mode complet", color: S2, points: pts("full", "score_gap"), markers: true },
    ], { yFormat: (v) => signed(v).replace("+0.00", "0"), refLines: [{ y: 0, label: "à égalité" }] });
    const tw = state.rows.filter((r) => typeof r.train_win === "number").map((r) => [r.iteration, r.train_win]);
    lineChart($("chart-trainwin"), [
      { name: "Brut", color: S1, points: tw, faint: true },
      { name: "Moyenne glissante", color: S1, points: movingAverage(tw) },
    ], { yFormat: (v) => `${Math.round(v * 100)} %`, includeZero: true });
    return;
  }
  $("eval-title").textContent = "Écart avec counting (évaluation)";
  $("eval-sub").textContent = "Têtes par manche de l'IA moins celles de counting, à 4 joueurs. Sous 0, l'IA fait mieux.";
  const ev = evalPoints();
  const evalSeries = ev.avg.length && !ev.reduced.length
    ? [{ name: "Moyenne des 2 modes", color: S1, points: ev.avg, markers: true }]
    : [
        { name: "Mode réduit", color: S1, points: ev.reduced, markers: ev.reduced.length < 40 },
        { name: "Mode complet", color: S2, points: ev.full, markers: ev.full.length < 40 },
      ];
  $("legend-eval").innerHTML = evalSeries.length > 1 ? evalSeries.map((s) => `<span style="--c:${s.color}">${s.name}</span>`).join("") : "";
  lineChart($("chart-eval"), evalSeries, {
    yFormat: (v) => signed(v).replace("+0.00", "0"),
    refLines: [{ y: 0, label: "niveau de counting" }],
    ariaLabel: "Écart avec counting au fil des itérations",
  });
}

function renderCharts() {
  renderEvalChart();

  const train = series("train_penalty");
  lineChart($("chart-train"), [
    { name: "Brut", color: S1, points: train, faint: true, hideInTooltip: false },
    { name: "Moyenne glissante", color: S1, points: movingAverage(train) },
  ], { yFormat: fmt(1) });

  lineChart($("chart-causes"), [
    { name: "6e carte", color: S1, points: movingAverage(series("penalty_sixth")) },
    { name: "Carte trop basse", color: S2, points: movingAverage(series("penalty_lowest")) },
  ], { yFormat: fmt(2), includeZero: true });

  const turns = state.rows.slice(-10).map((r) => r.penalty_by_turn).filter(Array.isArray);
  const bars = turns.length
    ? turns[0].map((_, i) => ({ label: `${i + 1}`, title: `Tour ${i + 1}`, value: turns.reduce((a, t) => a + t[i], 0) / turns.length }))
    : [];
  barChart($("chart-turns"), bars, { yFormat: fmt(2), valueName: "têtes par manche" });

  lineChart($("chart-entropy"), [{ name: "Entropie", color: S1, points: series("entropy") }], { yFormat: fmt(2), includeZero: true });
  lineChart($("chart-kl"), [{ name: "KL", color: S1, points: series("kl") }], {
    yFormat: fmt(3),
    includeZero: true,
    refLines: [{ y: 0.045, label: "arrêt anticipé" }],
  });
  lineChart($("chart-value"), [{ name: "Erreur", color: S1, points: series("value_loss") }], { yFormat: fmt(3), includeZero: true });
  const evPoints = series("explained_variance");
  if (evPoints.length) {
    lineChart($("chart-ev"), [{ name: "Variance expliquée", color: S1, points: evPoints }], { yFormat: fmt(2), includeZero: true });
  } else {
    $("chart-ev").innerHTML = `<p class="sub">Pas mesurée pour cet entraînement (ajoutée après).</p>`;
  }
  lineChart($("chart-speed"), [{ name: "Décisions/s", color: S1, points: series("decisions_per_second") }], {
    yFormat: (v) => Math.round(v).toLocaleString("fr"),
    includeZero: true,
  });
}

function renderTable() {
  const wrap = $("table-wrap");
  wrap.style.display = state.showTable ? "block" : "none";
  if (!state.showTable) return;
  const cols = [
    ["iteration", "Itération", 0],
    ["train_penalty", "Têtes/manche", 2],
    ["penalty_sixth", "dont 6e carte", 2],
    ["penalty_lowest", "dont trop basse", 2],
    ["eval_gap", "Écart vs counting", 2],
    ["entropy", "Entropie", 3],
    ["kl", "KL", 4],
    ["value_loss", "Erreur valeur", 3],
    ["explained_variance", "Var. expliquée", 2],
    ["decisions_per_second", "Décisions/s", 0],
  ];
  const rows = state.rows.slice(-30).reverse();
  wrap.innerHTML = `<h2>30 dernières itérations</h2><table><thead><tr>${cols.map((c) => `<th>${c[1]}</th>`).join("")}</tr></thead><tbody>${rows
    .map((r) => `<tr>${cols.map(([k, , d]) => `<td>${typeof r[k] === "number" ? r[k].toFixed(d) : "—"}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>`;
}

function renderStatus() {
  const info = state.info;
  if (!info) return;
  $("status").className = `status ${info.status}`;
  $("status").innerHTML = `<span class="dot"></span>${STATUS[info.status] || info.status}`;
  const ago = Math.max(0, Date.now() / 1000 - info.updated);
  $("updated").textContent = `mis à jour il y a ${duration(ago)}${info.device ? ` · ${info.device}` : ""}`;
}

function renderAll() {
  renderStatus();
  renderTiles();
  renderHints();
  renderCharts();
  renderTable();
}

// --- Données ---------------------------------------------------------------------

async function loadRuns() {
  const { runs } = await fetch("/api/runs").then((r) => r.json());
  const select = $("run");
  $("empty").style.display = runs.length ? "none" : "block";
  $("content").style.display = runs.length ? "block" : "none";
  const current = state.run;
  select.innerHTML = runs
    .map((r) => `<option value="${r.name}">${r.name}${r.status === "running" ? " (en cours)" : ""}</option>`)
    .join("");
  if (!runs.length) return;
  const wanted = new URLSearchParams(location.search).get("run");
  const pick = runs.find((r) => r.name === current) || runs.find((r) => r.name === wanted) || runs.find((r) => r.status === "running") || runs[0];
  select.value = pick.name;
  if (pick.name !== current) selectRun(pick.name);
}

async function selectRun(name) {
  state.run = name;
  state.rows = [];
  state.next = 0;
  history.replaceState(null, "", `?run=${encodeURIComponent(name)}`);
  await poll();
}

async function poll() {
  if (!state.run) return;
  const run = state.run;
  const res = await fetch(`/api/runs/${encodeURIComponent(run)}/metrics?since=${state.next}`);
  if (!res.ok || run !== state.run) return;
  const data = await res.json();
  if (data.next < state.next) {
    // fichier réécrit (entraînement relancé sous le même nom)
    state.rows = [];
    state.next = 0;
    return poll();
  }
  state.rows = state.rows.concat(data.rows);
  state.next = data.next;
  state.info = data.info;
  renderAll();
}

$("run").addEventListener("change", (e) => selectRun(e.target.value));
$("toggle-table").addEventListener("click", () => {
  state.showTable = !state.showTable;
  $("toggle-table").textContent = state.showTable ? "Masquer le tableau" : "Afficher le tableau";
  renderTable();
});
window.addEventListener("resize", () => renderCharts());

await loadRuns();
setInterval(poll, POLL_MS);
setInterval(loadRuns, 15000);
