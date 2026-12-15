// Tirage · laboratoire, page Évaluations.
// En tête, l'échelle Elo (python -m evaluation.ladder) : tous les joueurs à des tables mélangées.
// Puis tous les rapports (python -m evaluation) fusionnés : un classement des joueurs par configuration,
// une vue côte à côte (une mesure au choix), puis les duels (deux joueurs sur les mêmes donnes) en détail.

import { $, esc, COLORS, OPPONENTS, MODES, num, pct, pts, signed, pText, compact, duration, playerOf, intervalChart, scaleChart, hoverFocus, setFocus } from "/static/dash.js";

const state = { reports: [], players: [], configs: [], cells: new Map(), sort: null, open: null, duel: null, metric: "win_rate", ladder: null, ladMode: "reduced", ladPick: null };
const OPP_ORDER = ["counting", "smallest_gap", "random"];
const cfgKey = (r) => `${r.opponent}|${r.n_players}|${r.mode}|${r.target}`;
const cellKey = (spec, cfg) => `${spec}§${cfg}`;

// --- Joueurs ---------------------------------------------------------------------------------------
const tagOf = (p) => {
  if (p.kind !== "search") return "";
  const q = Object.fromEntries(new URLSearchParams(p.spec.split("?")[1] || ""));
  return `${q.samples || "?"}/${q.top_k || "?"}/${q.horizon || "?"}${q.margin ? " +g" : ""}`;
};
function describe(spec) {
  const p = playerOf(spec);
  const tag = tagOf(p);
  return { ...p, full: tag ? `${p.label} (${tag})` : p.label, detail: p.kind === "search" ? p.params.join(" · ") : p.kind === "rl" ? "réseau seul, sans simulation" : "heuristique" };
}
const playerBySpec = (spec) => state.players.find((p) => p.spec === spec);
const colorOf = (spec) => playerBySpec(spec)?.color || COLORS[8];
const cfgLabel = (c) => `${MODES[c.mode] || c.mode} · contre ${c.n_players - 1} ${OPPONENTS[c.opponent] || c.opponent}`;

/** Fusionne les rapports : pour chaque (joueur, configuration), la mesure la plus fournie puis la plus récente. */
function merge() {
  const configs = new Map();
  const cells = new Map();
  const specs = new Set();
  for (const rep of state.reports)
    for (const r of rep.results) {
      const key = cfgKey(r);
      configs.set(key, { key, opponent: r.opponent, n_players: r.n_players, mode: r.mode, target: r.target });
      for (const res of [r, r.baseline].filter(Boolean)) {
        specs.add(res.candidate);
        const ck = cellKey(res.candidate, key);
        const prev = cells.get(ck);
        const cand = { res, report: rep, n: (prev?.n || 0) + 1 };
        if (!prev || res.games > prev.res.games || (res.games === prev.res.games && rep.created > prev.report.created)) cells.set(ck, cand);
        else prev.n++;
      }
    }
  state.configs = [...configs.values()].sort(
    (a, b) => OPP_ORDER.indexOf(a.opponent) - OPP_ORDER.indexOf(b.opponent) || a.n_players - b.n_players || (a.mode === "reduced" ? -1 : 1) - (b.mode === "reduced" ? -1 : 1)
  );
  state.cells = cells;
  state.sort = state.configs[0]?.key;
  // Couleurs : dans l'ordre du classement initial, pour qu'elles ne bougent plus ensuite
  const players = [...specs].map(describe);
  const first = state.sort;
  players.sort((a, b) => (cell(b.spec, first)?.res.win_rate.mean ?? -1) - (cell(a.spec, first)?.res.win_rate.mean ?? -1));
  players.forEach((p, i) => (p.color = COLORS[i % COLORS.length]));
  state.players = players;
}
const cell = (spec, cfg) => state.cells.get(cellKey(spec, cfg));

// --- En-tête ------------------------------------------------------------------------------------------
function renderFacts() {
  const games = state.reports.reduce((a, r) => a + r.results.reduce((b, x) => b + x.games + (x.baseline?.games || 0), 0), 0);
  const duels = state.reports.filter((r) => r.baseline).length;
  const facts = [
    [state.players.length, "joueurs évalués"],
    [state.configs.length, "configurations"],
    [duels, "duels"],
    [compact(games), "parties jouées"],
  ];
  $("facts").innerHTML = facts.map(([v, k]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
}

// --- Échelle Elo -----------------------------------------------------------------------------------------
// Couleur : l'échelle de chaleur de la charte, du bas (violet) au haut (jaune pâle) de l'échelle.
const HEAT = ["#6a3fb5", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"];
function heat(t) {
  const x = Math.min(1, Math.max(0, t)) * (HEAT.length - 1);
  const i = Math.min(HEAT.length - 2, Math.floor(x));
  const [a, b] = [HEAT[i], HEAT[i + 1]].map((h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16)));
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * (x - i))).join(" ")})`;
}
const elo = (v) => String(Math.round(v)); // un Elo s'écrit d'un bloc : 1386
const ladBoard = () => state.ladder?.boards.find((b) => b.mode === state.ladMode && b.n_players === 4) || state.ladder?.boards.find((b) => b.mode === state.ladMode);
const ladLabel = (name) => {
  const p = playerOf(state.ladder.players[name] || name);
  return p.kind === "heur" ? p.label : `${p.name} · ${p.run}`;
};
function ladColors(board) {
  const r = board.ratings.map((x) => x.rating);
  const lo = Math.min(...r);
  const hi = Math.max(...r);
  return new Map(board.ratings.map((x) => [x.name, heat((x.rating - lo) / (hi - lo || 1))]));
}
function renderLadder() {
  const board = ladBoard();
  if (!board) return;
  const anchor = state.ladder.anchor;
  const color = ladColors(board);
  if (!board.ratings.some((r) => r.name === state.ladPick)) state.ladPick = board.ratings[0]?.name;
  $("ladder-note").textContent = `Tous les joueurs s'affrontent à des tables de ${board.n_players} tirées au hasard. Deux joueurs de la même table forment un duel : qui finit devant l'autre ? Le ${ladLabel(anchor)} est fixé à ${elo(state.ladder.anchor_rating)} ; 100 points d'écart ≈ 64 % des duels gagnés.`;
  scaleChart($("ladder-scale"), {
    caption: `Elo · ${state.ladMode === "reduced" ? "paquet réduit" : "104 cartes"}`,
    aria: "Classement Elo des joueurs",
    selected: `elo:${state.ladPick}`,
    format: elo,
    onPick: (key) => {
      state.ladPick = key.slice(4); // clés « elo:nom », pour ne pas se mêler à celles du reste de la page
      renderLadder();
    },
    items: board.ratings.map((r) => ({
      key: `elo:${r.name}`,
      label: ladLabel(r.name),
      sub: r.name === anchor ? "référence" : "",
      anchor: r.name === anchor,
      value: r.rating,
      low: r.low,
      high: r.high,
      color: color.get(r.name),
      detail:
        r.name === anchor
          ? `fixé à ${elo(r.rating)} : les autres se lisent par rapport à lui`
          : `intervalle à 95 % : ${elo(r.low)} – ${elo(r.high)}<br>${pct(r.win_rate)} de victoires sur ${num(r.games, 0)} parties`,
    })),
  });
  const pick = board.ratings.find((r) => r.name === state.ladPick);
  const others = board.ratings.filter((r) => r.name !== pick.name && board.duels[pick.name]?.[r.name]);
  $("ladder-duels").innerHTML =
    `<div class="lad-pick"><p class="cap">Ses duels</p><h3><b style="color:${color.get(pick.name)}">${elo(pick.rating)}</b>${esc(ladLabel(pick.name))}</h3>
      <p class="note">${pick.name === anchor ? "La référence de l'échelle." : `Intervalle à 95 % : ${elo(pick.low)} – ${elo(pick.high)}.`} Finit devant son voisin de table dans <b>${pct(pick.duel_rate)}</b> des duels, gagne ${pct(pick.win_rate)} des parties (le hasard : ${pct(board.chance_win)}).</p></div>
    <ul class="lad-vs">${others
      .map((r) => {
        const d = board.duels[pick.name][r.name];
        const rate = d.won / d.played;
        const [a, b] = rate >= 0.5 ? [50, rate * 100] : [rate * 100, 50];
        return `<li data-key="elo:${esc(r.name)}"><span class="lad-who" style="--c:${color.get(r.name)}"><i></i><span>contre ${esc(ladLabel(r.name))}</span><small>${num(d.played, 0)}</small></span>
          <span class="lad-bar" title="${num(d.won, 1)} duels gagnés sur ${num(d.played, 0)}"><span class="${rate >= 0.5 ? "up" : "down"}" style="left:${a}%;width:${b - a}%"></span></span><b>${pct(rate)}</b></li>`;
      })
      .join("")}</ul>`;
  const date = state.ladder.created ? new Date(state.ladder.created.replace(" ", "T")).toLocaleDateString("fr-FR", { day: "numeric", month: "long", year: "numeric" }) : "";
  $("ladder-foot").innerHTML =
    `<span>${compact(board.games)} parties · ${num(board.deals, 0)} donnes</span><span><i style="width:9px;height:9px;background:var(--ink2);transform:rotate(45deg)"></i>référence</span><span><i style="width:10px;height:14px;background:var(--ink2);opacity:.3"></i>au survol : intervalle à 95 %</span><span>chiffre à droite : part des duels gagnés, nombre de duels en gris</span>${date ? `<span>calculé le ${esc(date)}</span>` : ""}`;
}

// --- Classement --------------------------------------------------------------------------------------
function sortedPlayers() {
  const k = state.sort;
  return [...state.players].sort((a, b) => (cell(b.spec, k)?.res.win_rate.mean ?? -1) - (cell(a.spec, k)?.res.win_rate.mean ?? -1));
}
function renderBoard() {
  const cfgs = state.configs;
  const groups = [];
  for (const c of cfgs) {
    const g = `${c.opponent}|${c.n_players}`;
    if (groups.at(-1)?.g === g) groups.at(-1).n++;
    else groups.push({ g, n: 1, c });
  }
  const best = new Map(cfgs.map((c) => [c.key, Math.max(...state.players.map((p) => cell(p.spec, c.key)?.res.win_rate.mean ?? -1))]));
  const head =
    `<thead><tr><th rowspan="2">Joueur</th>${groups.map((g) => `<th class="grp" colspan="${g.n}">contre ${g.c.n_players - 1} ${OPPONENTS[g.c.opponent] || g.c.opponent}</th>`).join("")}</tr>` +
    `<tr>${cfgs.map((c) => `<th><button type="button" data-sort="${esc(c.key)}"${state.sort === c.key ? ' aria-sort="descending"' : ""}>${MODES[c.mode] || c.mode}</button></th>`).join("")}</tr></thead>`;
  const rows = sortedPlayers()
    .map((p, i) => {
      const cells = cfgs
        .map((c) => {
          const x = cell(p.spec, c.key);
          if (!x) return `<td class="wc none" title="Pas évalué dans cette configuration">·</td>`;
          const w = x.res.win_rate;
          const L = (v) => `${Math.max(0, Math.min(100, v * 100))}%`;
          return `<td class="wc${w.mean === best.get(c.key) && state.players.length > 1 ? " best" : ""}" style="--c:${p.color}" title="${pct(w.mean, 1)} ± ${pct(w.ci95, 1)} · ${x.res.games} parties · hasard ${pct(x.res.chance_win_rate)}">
            <div class="val"><b>${num(w.mean * 100, 1)}</b><small>± ${num(w.ci95 * 100, 1)}</small></div>
            <div class="scale"><span class="ci" style="left:${L(w.mean - w.ci95)};width:calc(${L(w.mean + w.ci95)} - ${L(w.mean - w.ci95)})"></span><span class="ch" style="left:${L(x.res.chance_win_rate)}"></span><span class="pt" style="left:calc(${L(w.mean)} - 1px)"></span></div>
          </td>`;
        })
        .join("");
      const link = p.run ? `<a href="/training?run=${encodeURIComponent(p.run)}" title="Voir son entraînement">${esc(p.label)}</a>` : esc(p.label);
      const main = `<tr class="hl-row${state.open === p.spec ? " sel" : ""}" data-key="${esc(p.spec)}" data-spec="${esc(p.spec)}" tabindex="0" aria-expanded="${state.open === p.spec}">
        <td><div class="pl"><span class="pl-sw${p.kind === "heur" ? " heur" : ""}" style="--c:${p.color}">${i + 1}</span><span class="pl-txt"><b>${link}${tagOf(p) ? ` <span class="muted mono">${tagOf(p)}</span>` : ""}</b><small>${esc(p.detail)}</small></span></div></td>${cells}</tr>`;
      return main + (state.open === p.spec ? detailRow(p, cfgs.length + 1) : "");
    })
    .join("");
  $("board").innerHTML = head + `<tbody>${rows}</tbody>`;
  $("board-foot").innerHTML =
    `<span><i style="width:14px;height:6px;background:var(--ink2);opacity:.45"></i>intervalle à 95 %</span><span><i style="width:1px;height:12px;background:var(--ink2)"></i>hasard (1 sur 4)</span><span><b class="mono" style="color:var(--accent)">orange</b> : meilleur de la colonne</span><span>· : pas évalué</span>`;
}

// Ligne dépliée : les mesures secondaires, configuration par configuration
function detailRow(p, span) {
  const rows = state.configs
    .map((c) => ({ c, x: cell(p.spec, c.key) }))
    .filter((r) => r.x)
    .map(({ c, x }) => {
      const r = x.res;
      const sig = r.p_value < 0.05 && r.win_rate.mean > r.chance_win_rate;
      return `<tr><td class="txt">${esc(cfgLabel(c))}</td><td>${pct(r.win_rate.mean, 1)} ± ${num(r.win_rate.ci95 * 100, 1)}</td><td>${pText(r.p_value)} <span class="verdict ${sig ? "yes" : ""}">${sig ? "> hasard" : "≈ hasard"}</span></td><td>${num(r.rank.mean, 2)}</td><td>${signed(r.score_gap.mean, 1)}</td><td>${num(r.heads_per_round.mean, 2)}</td><td>${num(r.games, 0)}</td><td class="txt"><a href="#duel-${esc(x.report.name)}" data-duel="${esc(x.report.name)}" class="link-btn">${esc(x.report.name)}</a>${x.n > 1 ? ` <span class="muted">+${x.n - 1}</span>` : ""}</td></tr>`;
    })
    .join("");
  return `<tr class="pl-more"><td colspan="${span}"><table class="tbl"><thead><tr><th>Configuration</th><th>Victoires</th><th>p (vs hasard)</th><th>Rang moyen</th><th>Écart de score</th><th>Têtes / manche</th><th>Parties</th><th>Rapport</th></tr></thead><tbody>${rows}</tbody></table></td></tr>`;
}

// --- Côte à côte ---------------------------------------------------------------------------------------
const METRICS = {
  win_rate: { note: "Taux de victoire et intervalle à 95 %. Pointillés : le hasard. À droite, c'est mieux.", f: (v) => pct(v, 0), ref: (c) => c.chance },
  rank: { note: "Place moyenne en fin de partie (1 = premier). À gauche, c'est mieux.", f: (v) => num(v, 2), ref: () => 2.5, refLabel: "milieu" },
  score_gap: { note: "Score final moins la moyenne des adversaires. Sous 0, le joueur finit devant : à gauche, c'est mieux.", f: (v) => signed(v, 0), ref: () => 0, refLabel: "à égalité" },
  heads_per_round: { note: "Têtes ramassées par manche. À gauche, c'est mieux.", f: (v) => num(v, 1) },
};
function renderForest() {
  const m = METRICS[state.metric];
  $("metric-note").textContent = m.note;
  const order = sortedPlayers();
  const groups = state.configs.map((c) => ({
    label: cfgLabel(c),
    items: order
      .map((p) => ({ p, x: cell(p.spec, c.key) }))
      .filter((r) => r.x)
      .map(({ p, x }) => ({ key: p.spec, color: p.color, label: p.full, value: x.res[state.metric].mean, ci: x.res[state.metric].ci95, detail: `${num(x.res.games, 0)} parties · rapport ${esc(x.report.name)}` })),
    chance: state.cells.size ? [...state.cells.values()].find((x) => cfgKey(x.res) === c.key)?.res.chance_win_rate : 0.25,
  }));
  const chance = groups.find((g) => Number.isFinite(g.chance))?.chance ?? 0.25;
  intervalChart($("forest"), {
    groups,
    format: m.f,
    ref: m.ref ? m.ref({ chance }) : undefined,
    refLabel: m.refLabel || (state.metric === "win_rate" ? "hasard" : ""),
    min: state.metric === "win_rate" ? 0 : undefined,
    labelWidth: 190,
    row: 14,
    aria: "Comparaison des joueurs par configuration",
  });
  $("forest-legend").innerHTML = order.map((p) => `<span class="hl-row" data-key="${esc(p.spec)}" style="--c:${p.color}"><i></i>${esc(p.full)}</span>`).join("");
}

// --- Duels ---------------------------------------------------------------------------------------------
function duelVerdict(rep) {
  const cmp = rep.results.filter((r) => r.comparison).map((r) => r.comparison);
  if (!cmp.length) return null;
  const diff = cmp.reduce((a, c) => a + c.win_diff.mean, 0) / cmp.length;
  const up = cmp.filter((c) => c.p_value_win < 0.05 && c.win_diff.mean > 0).length;
  const down = cmp.filter((c) => c.p_value_win < 0.05 && c.win_diff.mean < 0).length;
  // Vert (ou rouge) seulement si la majorité des configurations penche nettement d'un côté, et aucune de l'autre.
  const cls = up * 2 >= cmp.length && !down ? "win" : down * 2 >= cmp.length && !up ? "loss" : "even";
  const text = up && down ? "résultats partagés" : up ? `A devant dans ${up} config. sur ${cmp.length}` : down ? `B devant dans ${down} config. sur ${cmp.length}` : "pas de différence nette";
  return { diff, cls, text, n: cmp.length, up, down };
}
function renderDuels() {
  const duels = state.reports.filter((r) => r.baseline);
  // Colonnes choisies pour que la dernière rangée ne laisse pas une carte seule.
  $("duels").style.setProperty("--n", duels.length <= 4 ? Math.max(1, duels.length) : duels.length % 4 === 0 ? 4 : 3);
  $("duels").innerHTML = duels
    .map((rep) => {
      const a = describe(rep.candidate);
      const b = describe(rep.baseline);
      const v = duelVerdict(rep);
      return `<button type="button" class="duel" id="duel-${esc(rep.name)}" data-duel="${esc(rep.name)}" aria-pressed="${state.duel === rep.name}">
        <span class="duel-vs"><span style="--c:${colorOf(rep.candidate)}"><em>A</em><i></i><b>${esc(a.full)}</b></span><span style="--c:${colorOf(rep.baseline)}"><em>B</em><i></i><b>${esc(b.full)}</b></span></span>
        <span class="duel-res"><span class="big ${v?.cls || "even"}">${v ? pts(v.diff) : "—"}</span><span class="verdict ${v?.cls === "win" ? "yes" : v?.cls === "loss" ? "worse" : ""}">${v ? esc(v.text) : ""}</span></span>
        <span class="duel-meta">${esc(rep.name)} · ${rep.created?.slice(0, 10) || ""} · ${num(rep.deals, 0)} donnes × ${rep.results.length} config.</span>
      </button>`;
    })
    .join("");
  renderDuelDetail();
}
function renderDuelDetail() {
  const rep = state.reports.find((r) => r.name === state.duel);
  const box = $("duel-detail");
  if (!rep) {
    box.innerHTML = "";
    return;
  }
  const a = describe(rep.candidate);
  const b = describe(rep.baseline);
  const res = rep.results.filter((r) => r.comparison);
  box.innerHTML = `
    <div class="sec-head"><h3>${esc(a.full)} <span class="muted">moins</span> ${esc(b.full)}</h3><span class="note mono">${esc(rep.created || "")} · graine ${rep.seed ?? "—"} · ${duration(rep.seconds)}</span></div>
    ${rep.note ? `<div class="callout"><b>Note :</b> ${esc(rep.note)}</div>` : ""}
    <div class="cgrid">
      <figure class="cc"><figcaption><h3>Victoires : A − B</h3><span class="note">Différence appariée, donne par donne. À droite de 0, A gagne plus souvent.</span></figcaption><div id="dd-win"></div></figure>
      <figure class="cc"><figcaption><h3>Écart de score : A − B</h3><span class="note">Négatif : A finit plus loin devant ses adversaires que B.</span></figcaption><div id="dd-gap"></div></figure>
    </div>
    <div class="tbl-wrap" style="margin-top:14px"><table class="tbl"><thead><tr><th>Configuration</th><th>Victoires A</th><th>Victoires B</th><th>A − B</th><th>p</th><th>Verdict</th><th>Écart de score A − B</th><th>Têtes A − B</th></tr></thead><tbody>${res
      .map((r) => {
        const c = r.comparison;
        const sig = c.p_value_win < 0.05;
        const v = sig ? (c.win_diff.mean > 0 ? `<span class="verdict yes">A meilleur</span>` : `<span class="verdict worse">B meilleur</span>`) : `<span class="verdict">pas de différence</span>`;
        return `<tr><td class="txt">${esc(cfgLabel(r))}</td><td>${pct(r.win_rate.mean, 1)}</td><td>${pct(r.baseline.win_rate.mean, 1)}</td><td>${pts(c.win_diff.mean)} ± ${num(c.win_diff.ci95 * 100, 1)}</td><td>${pText(c.p_value_win)}</td><td>${v}</td><td>${signed(c.score_gap_diff.mean, 1)} ± ${num(c.score_gap_diff.ci95, 1)}</td><td>${signed(c.heads_diff.mean, 2)}</td></tr>`;
      })
      .join("")}</tbody></table></div>`;
  const item = (r, f, ci) => ({ key: rep.candidate, color: colorOf(rep.candidate), label: "A − B", value: f(r.comparison).mean, ci: f(r.comparison).ci95, detail: `p = ${pText(ci(r.comparison))} · ${r.comparison.deals} donnes communes` });
  intervalChart($("dd-win"), { groups: res.map((r) => ({ label: cfgLabel(r), items: [item(r, (c) => c.win_diff, (c) => c.p_value_win)] })), ref: 0, refLabel: "aucune différence", format: (v) => pts(v, 0), labelWidth: 170, row: 12 });
  intervalChart($("dd-gap"), { groups: res.map((r) => ({ label: cfgLabel(r), items: [item(r, (c) => c.score_gap_diff, (c) => c.p_value_score)] })), ref: 0, refLabel: "aucune différence", format: (v) => signed(v, 0), labelWidth: 170, row: 12 });
}

// --- Démarrage -------------------------------------------------------------------------------------------
async function init() {
  try {
    const ladder = await fetch("/api/ladder").then((r) => (r.ok ? r.json() : null));
    state.ladder = ladder?.boards?.length ? ladder : null;
  } catch {
    state.ladder = null;
  }
  if (state.ladder) {
    if (!state.ladder.boards.some((b) => b.mode === state.ladMode)) state.ladMode = state.ladder.boards[0].mode;
    $("ladder-sec").hidden = false;
    document.querySelectorAll("#ladder-mode button").forEach((b) => (b.hidden = !state.ladder.boards.some((x) => x.mode === b.dataset.v)));
    $("ladder-mode").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]");
      if (!b) return;
      state.ladMode = b.dataset.v;
      $("ladder-mode").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
      renderLadder();
    });
    for (const id of ["ladder-scale", "ladder-duels"]) hoverFocus($(id));
  }
  let list = [];
  try {
    list = (await fetch("/api/reports").then((r) => r.json())).reports || [];
    state.reports = (await Promise.all(list.map((r) => fetch(`/api/reports/${encodeURIComponent(r.name)}`).then((x) => (x.ok ? x.json() : null))))).filter(Boolean);
  } catch {
    state.reports = [];
  }
  state.reports.forEach((r, i) => (r.name ||= list[i]?.name));
  const any = state.reports.length > 0 || !!state.ladder;
  $("empty").hidden = any;
  $("content").hidden = !any;
  if (state.ladder) renderLadder(); // après l'affichage : le graphique a besoin de sa largeur
  if (!state.reports.length) {
    document.querySelectorAll("#content > :not(.ev-head):not(#ladder-sec)").forEach((el) => (el.hidden = true));
    return;
  }
  merge();

  const q = new URLSearchParams(location.search);
  const wanted = q.get("player");
  if (wanted && playerBySpec(wanted)) state.open = wanted;
  const duels = state.reports.filter((r) => r.baseline);
  state.duel = q.get("duel") && duels.some((d) => d.name === q.get("duel")) ? q.get("duel") : (wanted && duels.find((d) => d.candidate === wanted || d.baseline === wanted)?.name) || duels[0]?.name || null;

  renderFacts();
  renderBoard();
  renderForest();
  renderDuels();
  if (state.open) document.querySelector(`[data-spec="${CSS.escape(state.open)}"]`)?.scrollIntoView({ block: "center" });

  $("board").addEventListener("click", (e) => {
    const s = e.target.closest("[data-sort]");
    if (s) {
      state.sort = s.dataset.sort;
      renderBoard();
      renderForest();
      return;
    }
    const d = e.target.closest("[data-duel]");
    if (d) {
      e.preventDefault();
      openDuel(d.dataset.duel, true);
      return;
    }
    if (e.target.closest("a")) return;
    const row = e.target.closest("tr[data-spec]");
    if (!row) return;
    state.open = state.open === row.dataset.spec ? null : row.dataset.spec;
    renderBoard();
  });
  $("board").addEventListener("keydown", (e) => {
    const row = e.target.closest("tr[data-spec]");
    if (row && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      row.click();
    }
  });
  $("metric").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-v]");
    if (!b) return;
    state.metric = b.dataset.v;
    $("metric").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    renderForest();
  });
  $("duels").addEventListener("click", (e) => {
    const d = e.target.closest("[data-duel]");
    if (d) openDuel(d.dataset.duel, false);
  });
  for (const id of ["board", "forest-legend", "duels"]) hoverFocus($(id));
  document.addEventListener("keydown", (e) => e.key === "Escape" && setFocus(null));
}
function openDuel(name, scroll) {
  state.duel = name;
  document.querySelectorAll(".duel").forEach((x) => x.setAttribute("aria-pressed", x.dataset.duel === name));
  renderDuelDetail();
  if (scroll) $(`duel-${name}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
}

init();
