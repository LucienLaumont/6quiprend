import { intervalChart } from "/static/charts.js";

const $ = (id) => document.getElementById(id);
const S1 = "var(--series-1)";
const S2 = "var(--series-2)";
const pct = (v, d = 1) => `${(v * 100).toFixed(d)} %`;
const signedPct = (v) => `${v > 0 ? "+" : ""}${(v * 100).toFixed(1)} pts`;
const signed = (v, d = 2) => `${v > 0 ? "+" : ""}${v.toFixed(d)}`;
const MODES = { reduced: "réduit", full: "complet" };

function playerLabel(spec) {
  if (!spec) return "";
  if (spec.startsWith("search:")) {
    const [path, query] = spec.slice(7).split("?");
    return `Conseiller (${path.split("/").slice(-2, -1)[0]}${query ? ", " + query.replaceAll("&", ", ") : ""})`;
  }
  if (spec.startsWith("rl:")) return `Réseau (${spec.split("/").slice(-2, -1)[0]})`;
  return spec;
}

const configLabel = (r) => `${MODES[r.mode] || r.mode} · ${r.n_players} j. · vs ${r.opponent}`;

function pText(p) {
  if (!isFinite(p)) return "—";
  if (p < 1e-4) return "< 0,0001";
  return p.toFixed(4).replace(".", ",");
}

function verdict(p, better) {
  if (!isFinite(p)) return `<span class="verdict no">indéterminé</span>`;
  if (p < 0.05 && better) return `<span class="verdict yes">${p < 0.001 ? "très significatif" : "significatif"}</span>`;
  if (p < 0.05 && !better) return `<span class="verdict worse">significativement moins bien</span>`;
  return `<span class="verdict no">non significatif</span>`;
}

function render(report) {
  const results = report.results;
  $("meta").textContent = `${report.created} · ${report.deals} donnes par configuration · graine ${report.seed ?? "—"} · ${Math.round(report.seconds)} s`;

  const cand = playerLabel(report.candidate);
  const base = playerLabel(report.baseline);
  const wins = results.map((r) => r.win_rate.mean);
  const chance = results.map((r) => r.chance_win_rate);
  const avgWin = wins.reduce((a, b) => a + b, 0) / wins.length;
  const avgChance = chance.reduce((a, b) => a + b, 0) / chance.length;
  const games = results.reduce((a, r) => a + r.games, 0);
  let headline = `<b>${pct(avgWin)}</b> de victoires pour ${cand} en moyenne sur ${results.length} configuration${results.length > 1 ? "s" : ""} (${games.toLocaleString("fr")} parties), contre ${pct(avgChance)} attendus au hasard.`;
  if (results.some((r) => r.comparison)) {
    const diffs = results.filter((r) => r.comparison).map((r) => r.comparison.win_diff.mean);
    const d = diffs.reduce((a, b) => a + b, 0) / diffs.length;
    headline += ` Face à ${base} sur les mêmes donnes : <b>${signedPct(d)}</b> de victoires en moyenne.`;
  }
  $("headline").innerHTML = headline;

  // Taux de victoire (candidat, et joueur de comparaison s'il existe)
  const items = [];
  for (const r of results) {
    items.push({ label: configLabel(r), value: r.win_rate.mean, ci: r.win_rate.ci95, color: S1, detail: `${cand} · ${r.games} parties · p = ${pText(r.p_value)}` });
    if (r.baseline) items.push({ label: "", value: r.baseline.win_rate.mean, ci: r.baseline.win_rate.ci95, color: S2, detail: `${base} · ${r.baseline.games} parties` });
  }
  $("legend-win").innerHTML = `<span style="--c:${S1}">${cand}</span>` + (report.baseline ? `<span style="--c:${S2}">${base}</span>` : "");
  intervalChart($("chart-win"), items, { ref: avgChance, refLabel: "hasard", format: (v) => pct(v, 0), min: 0 });

  // Comparaison appariée
  const cmp = results.filter((r) => r.comparison);
  $("cmp-panel").style.display = cmp.length ? "" : "none";
  if (cmp.length) {
    $("cmp-sub").textContent = `Différence de taux de victoire ${cand} − ${base}, donne par donne. À droite de 0 : ${cand} gagne plus souvent.`;
    intervalChart(
      $("chart-cmp"),
      cmp.map((r) => ({
        label: configLabel(r),
        value: r.comparison.win_diff.mean,
        ci: r.comparison.win_diff.ci95,
        color: S1,
        detail: `p = ${pText(r.comparison.p_value_win)} · ${r.comparison.deals} donnes communes`,
      })),
      { ref: 0, refLabel: "aucune différence", format: signedPct }
    );
  }

  // Écart de score
  const gapItems = [];
  for (const r of results) {
    gapItems.push({ label: configLabel(r), value: r.score_gap.mean, ci: r.score_gap.ci95, color: S1, detail: cand });
    if (r.baseline) gapItems.push({ label: "", value: r.baseline.score_gap.mean, ci: r.baseline.score_gap.ci95, color: S2, detail: base });
  }
  intervalChart($("chart-gap"), gapItems, { ref: 0, refLabel: "à égalité", format: (v) => signed(v, 1) });

  // Tableau
  const rows = results
    .map((r) => {
      const main = `<tr>
        <td>${configLabel(r)}</td><td>${playerLabel(r.candidate)}</td><td>${r.games}</td>
        <td>${pct(r.win_rate.mean)} ± ${pct(r.win_rate.ci95)}</td><td>${pct(r.chance_win_rate)}</td>
        <td>${pText(r.p_value)}</td><td>${verdict(r.p_value, r.win_rate.mean > r.chance_win_rate)}</td>
        <td>${r.rank.mean.toFixed(2)}</td><td>${signed(r.score_gap.mean, 1)} ± ${r.score_gap.ci95.toFixed(1)}</td>
        <td>${r.heads_per_round.mean.toFixed(2)}</td></tr>`;
      if (!r.comparison) return main;
      const c = r.comparison;
      return main + `<tr><td></td><td>${playerLabel(r.baseline.candidate)}</td><td>${r.baseline.games}</td>
        <td>${pct(r.baseline.win_rate.mean)} ± ${pct(r.baseline.win_rate.ci95)}</td><td>${pct(r.baseline.chance_win_rate)}</td>
        <td>${pText(r.baseline.p_value)}</td><td>${verdict(r.baseline.p_value, r.baseline.win_rate.mean > r.baseline.chance_win_rate)}</td>
        <td>${r.baseline.rank.mean.toFixed(2)}</td><td>${signed(r.baseline.score_gap.mean, 1)} ± ${r.baseline.score_gap.ci95.toFixed(1)}</td>
        <td>${r.baseline.heads_per_round.mean.toFixed(2)}</td></tr>
        <tr><td></td><td><i>Différence appariée</i></td><td>${c.deals} donnes</td>
        <td>${signedPct(c.win_diff.mean)} ± ${(c.win_diff.ci95 * 100).toFixed(1)}</td><td></td>
        <td>${pText(c.p_value_win)}</td><td>${verdict(c.p_value_win, c.win_diff.mean > 0)}</td><td></td>
        <td>${signed(c.score_gap_diff.mean, 1)} ± ${c.score_gap_diff.ci95.toFixed(1)}</td><td>${signed(c.heads_diff.mean)}</td></tr>`;
    })
    .join("");
  $("table").innerHTML = `<table><thead><tr><th>Configuration</th><th>Joueur</th><th>Parties</th><th>Victoires (IC 95 %)</th><th>Hasard</th><th>p</th><th>Verdict</th><th>Rang moyen</th><th>Écart de score</th><th>Têtes/manche</th></tr></thead><tbody>${rows}</tbody></table>`;
}

async function load(name) {
  history.replaceState(null, "", `?report=${encodeURIComponent(name)}`);
  const report = await fetch(`/api/reports/${encodeURIComponent(name)}`).then((r) => r.json());
  render(report);
  window.onresize = () => render(report);
}

async function init() {
  const { reports } = await fetch("/api/reports").then((r) => r.json());
  $("empty").style.display = reports.length ? "none" : "block";
  $("content").style.display = reports.length ? "flex" : "none";
  if (!reports.length) return;
  $("report").innerHTML = reports.map((r) => `<option value="${r.name}">${r.name} (${r.created})</option>`).join("");
  const wanted = new URLSearchParams(location.search).get("report");
  const pick = reports.find((r) => r.name === wanted) || reports[0];
  $("report").value = pick.name;
  $("report").addEventListener("change", (e) => load(e.target.value));
  await load(pick.name);
}

init();
