// Tirage · laboratoire : briques communes aux pages Entraînements et Évaluations.
// Formats, noms des modèles, mise en avant au survol, et graphiques SVG (courbes, intervalles, barres)
// dessinés à la taille de leur boîte et redessinés quand elle change.

export const $ = (id) => document.getElementById(id);
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const zoom = () => parseFloat(getComputedStyle(document.documentElement).zoom) || 1;

// Couleurs des séries : celles des joueurs de Tirage (validées sur le fond sombre).
export const COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263", "#9a93ad"];

// --- Nombres -----------------------------------------------------------------------------------
export const num = (v, d = 1) => (Number.isFinite(v) ? v.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d }) : "—");
export const pct = (v, d = 0) => (Number.isFinite(v) ? `${num(v * 100, d)} %` : "—");
export const signed = (v, d = 1) => (Number.isFinite(v) ? `${v > 0 ? "+" : v < 0 ? "−" : "±"}${num(Math.abs(v), d)}` : "—");
export const pts = (v, d = 1) => `${signed(v * 100, d)} pts`;
export function compact(n) {
  if (!Number.isFinite(n)) return "—";
  if (n >= 1e6) return `${num(n / 1e6, n >= 1e7 ? 1 : 2)} M`;
  if (n >= 1e3) return `${num(n / 1e3, 0)} k`;
  return num(n, 0);
}
export function duration(s) {
  if (!Number.isFinite(s)) return "—";
  s = Math.round(s);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h >= 24) return `${Math.floor(h / 24)} j ${h % 24} h`;
  return h ? `${h} h ${String(m).padStart(2, "0")}` : m ? `${m} min` : `${s} s`;
}
export function pText(p) {
  if (!Number.isFinite(p)) return "—";
  if (p < 1e-4) return "< 0,0001";
  return p < 0.01 ? num(p, 4) : num(p, 2);
}

/** Tête dessinée pour Tirage (même tracé que tirage.js), pour les unités « têtes ». */
export const HEAD = `<svg class="hd" viewBox="0 0 24 24" aria-hidden="true"><path d="M7.4 9.2C4.6 9 2.9 7.3 2.3 4.5c1.5 1.3 3.3 2 5.4 2.1h8.6c2.1-.1 3.9-.8 5.4-2.1-.6 2.8-2.3 4.5-5.1 4.7l-1.1 8.1c-.3 2-1.6 3.4-3.5 3.4s-3.2-1.4-3.5-3.4z"/></svg>`;

// --- Joueurs ----------------------------------------------------------------------------------
const HEURISTICS = { counting: "Compteur", smallest_gap: "Écart", random: "Hasard" };
export const OPPONENTS = { counting: "Compteurs", smallest_gap: "Écarts", random: "Hasards" };
export const MODES = { reduced: "réduit", full: "complet" };

/** Décrit un joueur à partir de sa spécification (rl:…, search:…?…, ou heuristique). */
export function playerOf(spec) {
  const s = String(spec || "");
  if (s.startsWith("search:") || s.startsWith("rl:")) {
    const search = s.startsWith("search:");
    const [path, query = ""] = s.slice(search ? 7 : 3).split("?");
    const run = path.split("/").slice(-2, -1)[0] || path;
    const q = Object.fromEntries(new URLSearchParams(query));
    const params = [];
    if (search) {
      if (q.samples) params.push(`${q.samples} simulations`);
      if (q.top_k) params.push(`${q.top_k} candidates`);
      if (q.horizon) params.push(`horizon ${q.horizon}`);
      if (q.margin) params.push("garde-fou");
    }
    return { spec: s, kind: search ? "search" : "rl", run, params, name: search ? "Conseiller" : "Réseau", label: `${search ? "Conseiller" : "Réseau"} · ${run}` };
  }
  const name = HEURISTICS[s] || s;
  return { spec: s, kind: "heur", run: null, params: [], name, label: name };
}

// --- Mise en avant : survoler un élément estompe tout ce qui ne le concerne pas, partout -----------
// Tout élément qui porte data-key="…" participe ; on peut survoler une ligne de liste ou une courbe.
let focusKey = null;
export function setFocus(key) {
  if (key === focusKey) return;
  focusKey = key;
  if (key) document.body.dataset.focus = key;
  else delete document.body.dataset.focus;
  document.querySelectorAll("[data-key]").forEach((el) => el.classList.toggle("on", !!key && el.dataset.key === key));
}
/** Branche la mise en avant sur un conteneur : survol et focus clavier des éléments data-key. */
export function hoverFocus(root) {
  root.addEventListener("pointerover", (e) => setFocus(e.target.closest("[data-key]")?.dataset.key || null));
  root.addEventListener("pointerleave", () => setFocus(null));
  root.addEventListener("focusin", (e) => setFocus(e.target.closest("[data-key]")?.dataset.key || null));
  root.addEventListener("focusout", () => setFocus(null));
}

// --- Infobulle ------------------------------------------------------------------------------------
let tipEl = null;
export function showTip(evt, html) {
  if (!tipEl) {
    tipEl = document.createElement("div");
    tipEl.className = "dtip";
    tipEl.setAttribute("role", "tooltip");
    document.body.appendChild(tipEl);
  }
  tipEl.innerHTML = html;
  tipEl.hidden = false;
  const z = zoom();
  const cx = evt.clientX / z;
  const cy = evt.clientY / z;
  const w = tipEl.offsetWidth;
  const h = tipEl.offsetHeight;
  const vw = innerWidth / z;
  const vh = innerHeight / z;
  tipEl.style.left = `${cx + 16 + w > vw - 8 ? cx - w - 16 : cx + 16}px`;
  tipEl.style.top = `${clamp(cy - h / 2, 8, vh - h - 8)}px`;
}
export const hideTip = () => tipEl && (tipEl.hidden = true);

// --- SVG ------------------------------------------------------------------------------------------
const NS = "http://www.w3.org/2000/svg";
function svgEl(name, attrs = {}, parent = null) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}
function niceTicks(lo, hi, count = 4) {
  if (!(hi > lo)) {
    const pad = Math.abs(lo) * 0.1 || 1;
    lo -= pad;
    hi += pad;
  }
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const start = Math.floor(lo / step + 1e-9) * step;
  const end = Math.ceil(hi / step - 1e-9) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}
// Redessine un graphique quand sa boîte change de largeur.
const observed = new WeakMap();
function redrawOnResize(el, draw) {
  const prev = observed.get(el);
  if (prev) prev.draw = draw;
  else {
    const entry = { draw, w: el.clientWidth };
    observed.set(el, entry);
    new ResizeObserver(() => {
      if (Math.abs(el.clientWidth - entry.w) < 2) return;
      entry.w = el.clientWidth;
      entry.draw();
    }).observe(el);
  }
}
function empty(el, text) {
  el.innerHTML = `<p class="chart-empty">${esc(text)}</p>`;
}

/**
 * Courbes. series : [{ key, color, label, points: [[x, y]], dash, faint, markers }].
 * Survol : un repère vertical et la valeur de chaque série à cet endroit.
 */
export function lineChart(el, opts) {
  const draw = () => {
    const series = opts.series.filter((s) => s.points.length);
    if (!series.length) return empty(el, opts.empty || "Pas de données pour cette sélection.");
    const W = Math.max(160, el.clientWidth);
    const H = opts.height || 200;
    const M = { top: 10, right: 12, bottom: 22, left: 44 };
    const all = series.flatMap((s) => s.points);
    let x0 = Math.min(...all.map((p) => p[0]));
    let x1 = Math.max(...all.map((p) => p[0]));
    if (x1 === x0) x1 = x0 + 1;
    const ys = all.map((p) => p[1]).concat((opts.refs || []).map((r) => r.y));
    let y0 = Math.min(...ys);
    let y1 = Math.max(...ys);
    if (opts.includeZero) {
      y0 = Math.min(0, y0);
      y1 = Math.max(0, y1);
    }
    if (opts.yMin !== undefined) y0 = Math.min(y0, opts.yMin);
    if (opts.yMax !== undefined) y1 = Math.max(y1, opts.yMax);
    const yt = niceTicks(y0, y1, 4);
    y0 = yt[0];
    y1 = yt[yt.length - 1];
    const X = (v) => M.left + ((v - x0) / (x1 - x0)) * (W - M.left - M.right);
    const Y = (v) => M.top + (1 - (v - y0) / (y1 - y0)) * (H - M.top - M.bottom);
    const fy = opts.yFormat || ((v) => num(v, 2));
    const fx = opts.xFormat || ((v) => num(v, 0));

    el.innerHTML = "";
    const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": opts.aria || "" }, el);
    const grid = svgEl("g", { class: "grid" }, svg);
    for (const t of yt) {
      svgEl("line", { x1: M.left, x2: W - M.right, y1: Y(t), y2: Y(t) }, grid);
      svgEl("text", { x: M.left - 8, y: Y(t) + 3.5, "text-anchor": "end" }, grid).textContent = fy(t);
    }
    for (const t of niceTicks(x0, x1, Math.max(2, Math.floor((W - M.left) / 110)))) {
      if (t < x0 || t > x1) continue;
      svgEl("text", { x: X(t), y: H - 6, "text-anchor": "middle" }, grid).textContent = fx(t);
    }
    for (const r of opts.refs || []) {
      svgEl("line", { x1: M.left, x2: W - M.right, y1: Y(r.y), y2: Y(r.y), class: "ref" }, svg);
      if (r.label) svgEl("text", { x: W - M.right - 2, y: Y(r.y) - 5, "text-anchor": "end", class: "ref-label" }, svg).textContent = r.label;
    }
    for (const s of series) {
      const d = s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
      svgEl("path", { d, class: `line${s.faint ? " faint" : ""}`, stroke: s.color, "stroke-dasharray": s.dash || null, "data-key": s.key }, svg);
      if (s.markers ?? s.points.length <= 24)
        for (const p of s.points) svgEl("circle", { cx: X(p[0]), cy: Y(p[1]), r: 2.6, fill: s.color, class: "mark", "data-key": s.key }, svg);
    }

    // Survol : repère et valeurs au plus près
    const cross = svgEl("line", { y1: M.top, y2: H - M.bottom, class: "cross", visibility: "hidden" }, svg);
    const dots = svgEl("g", {}, svg);
    const hit = svgEl("rect", { x: M.left, y: M.top, width: W - M.left - M.right, height: H - M.top - M.bottom, class: "hit" }, svg);
    const live = series.filter((s) => !s.hideInTip);
    hit.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * W;
      const xv = x0 + ((px - M.left) / (W - M.left - M.right)) * (x1 - x0);
      const tol = (x1 - x0) * 0.04;
      const near = live
        .map((s) => {
          let best = null;
          for (const p of s.points) if (!best || Math.abs(p[0] - xv) < Math.abs(best[0] - xv)) best = p;
          return best && Math.abs(best[0] - xv) <= Math.max(tol, (x1 - x0) / Math.max(s.points.length, 1)) ? { s, p: best } : null;
        })
        .filter(Boolean);
      if (!near.length) return hideTip();
      const xs = near[0].p[0];
      cross.setAttribute("x1", X(xs));
      cross.setAttribute("x2", X(xs));
      cross.setAttribute("visibility", "visible");
      dots.innerHTML = "";
      for (const { s, p } of near) svgEl("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, class: "dot", "data-key": s.key }, dots);
      const order = [...near].sort((a, b) => (opts.lowerBetter ? a.p[1] - b.p[1] : b.p[1] - a.p[1]));
      showTip(
        e,
        `<p class="cap">${esc(opts.xName || "itération")} ${fx(xs)}</p>` +
          order
            .map(({ s, p }) => `<div data-key="${esc(s.key)}"><i style="background:${s.color}${s.dash ? ";opacity:.6" : ""}"></i><span>${esc(s.label)}</span><b>${fy(p[1])}</b></div>`)
            .join("")
      );
    });
    hit.addEventListener("pointerleave", () => {
      cross.setAttribute("visibility", "hidden");
      dots.innerHTML = "";
      hideTip();
    });
    if (document.body.dataset.focus) setFocusAgain();
  };
  redrawOnResize(el, draw);
  draw();
}
const setFocusAgain = () => {
  const k = document.body.dataset.focus;
  document.querySelectorAll("[data-key]").forEach((el) => el.classList.toggle("on", el.dataset.key === k));
};

/**
 * Intervalles par groupe : une ligne par groupe (configuration), un point ± intervalle par joueur.
 * groups : [{ label, items: [{ key, color, label, value, ci, detail }] }].
 */
export function intervalChart(el, opts) {
  const draw = () => {
    const groups = opts.groups.filter((g) => g.items.length);
    if (!groups.length) return empty(el, opts.empty || "Rien à comparer.");
    const W = Math.max(280, el.clientWidth);
    const L = opts.labelWidth ?? 150;
    const ROW = opts.row || 13;
    const PAD = 12;
    const M = { top: 8, right: 16, bottom: 24, left: L + 16 };
    const heights = groups.map((g) => g.items.length * ROW + PAD * 2);
    const H = M.top + heights.reduce((a, b) => a + b, 0) + M.bottom;
    const vals = groups.flatMap((g) => g.items.flatMap((i) => [i.value - (i.ci || 0), i.value + (i.ci || 0)]));
    if (opts.ref !== undefined) vals.push(opts.ref);
    let v0 = Math.min(...vals, opts.min ?? Infinity);
    let v1 = Math.max(...vals, opts.max ?? -Infinity);
    const ticks = niceTicks(v0, v1, Math.max(3, Math.floor((W - L) / 90)));
    v0 = ticks[0];
    v1 = ticks[ticks.length - 1];
    const X = (v) => M.left + ((v - v0) / (v1 - v0)) * (W - M.left - M.right);
    const f = opts.format || ((v) => num(v, 2));

    el.innerHTML = "";
    const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": opts.aria || "" }, el);
    const grid = svgEl("g", { class: "grid" }, svg);
    for (const t of ticks) {
      svgEl("line", { x1: X(t), x2: X(t), y1: M.top, y2: H - M.bottom }, grid);
      svgEl("text", { x: X(t), y: H - 7, "text-anchor": "middle" }, grid).textContent = f(t);
    }
    if (opts.ref !== undefined) {
      svgEl("line", { x1: X(opts.ref), x2: X(opts.ref), y1: M.top, y2: H - M.bottom, class: "ref" }, svg);
      const right = X(opts.ref) > W - M.right - 110; // trop près du bord droit : l'étiquette passe à gauche du trait
      if (opts.refLabel) svgEl("text", { x: X(opts.ref) + (right ? -5 : 5), y: M.top + 9, "text-anchor": right ? "end" : "start", class: "ref-label" }, svg).textContent = opts.refLabel;
    }
    let y = M.top;
    groups.forEach((g, gi) => {
      const h = heights[gi];
      if (gi) svgEl("line", { x1: 0, x2: W - M.right, y1: y, y2: y, class: "sep" }, svg);
      const t = svgEl("text", { x: 0, y: y + h / 2 + (g.sub ? -2 : 4), class: "glabel" }, svg);
      t.textContent = g.label;
      if (g.sub) svgEl("text", { x: 0, y: y + h / 2 + 12, class: "gsub" }, svg).textContent = g.sub;
      g.items.forEach((it, i) => {
        const cy = y + PAD + ROW * i + ROW / 2;
        const grp = svgEl("g", { class: "ival", "data-key": it.key }, svg);
        if (it.ci) svgEl("line", { x1: X(it.value - it.ci), x2: X(it.value + it.ci), y1: cy, y2: cy, stroke: it.color, class: "whisker" }, grp);
        svgEl("circle", { cx: X(it.value), cy, r: 4, fill: it.color }, grp);
        const hit = svgEl("rect", { x: M.left, y: cy - ROW / 2, width: W - M.left - M.right, height: ROW, class: "hit" }, grp);
        hit.addEventListener("pointermove", (e) =>
          showTip(e, `<p class="cap">${esc(g.label)}</p><div><i style="background:${it.color}"></i><span>${esc(it.label)}</span><b>${f(it.value)}${it.ci ? ` ± ${f(it.ci).replace(/^[+−±]/, "")}` : ""}</b></div>${it.detail ? `<p class="tsub">${it.detail}</p>` : ""}`)
        );
        hit.addEventListener("pointerleave", hideTip);
      });
      y += h;
    });
    if (document.body.dataset.focus) setFocusAgain();
  };
  redrawOnResize(el, draw);
  draw();
}

/** Barres groupées : categories (abscisse), series [{ key, color, label, values }]. */
export function barChart(el, opts) {
  const draw = () => {
    const series = opts.series.filter((s) => s.values?.length);
    if (!series.length) return empty(el, opts.empty || "Pas de données.");
    const W = Math.max(240, el.clientWidth);
    const H = opts.height || 200;
    const M = { top: 10, right: 12, bottom: 22, left: 44 };
    const max = Math.max(...series.flatMap((s) => s.values));
    const yt = niceTicks(0, max, 4);
    const y1 = yt[yt.length - 1];
    const Y = (v) => M.top + (1 - v / y1) * (H - M.top - M.bottom);
    const n = opts.categories.length;
    const band = (W - M.left - M.right) / n;
    const bw = Math.min(26, (band * 0.72) / series.length);
    const fy = opts.yFormat || ((v) => num(v, 2));
    el.innerHTML = "";
    const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": opts.aria || "" }, el);
    const grid = svgEl("g", { class: "grid" }, svg);
    for (const t of yt) {
      svgEl("line", { x1: M.left, x2: W - M.right, y1: Y(t), y2: Y(t) }, grid);
      svgEl("text", { x: M.left - 8, y: Y(t) + 3.5, "text-anchor": "end" }, grid).textContent = fy(t);
    }
    opts.categories.forEach((c, ci) => {
      const cx = M.left + band * ci + band / 2;
      svgEl("text", { x: cx, y: H - 6, "text-anchor": "middle" }, grid).textContent = c;
      series.forEach((s, si) => {
        const v = s.values[ci];
        if (!Number.isFinite(v)) return;
        const x = cx - (bw * series.length) / 2 + bw * si;
        const r = svgEl("rect", { x: x + 1, y: Y(v), width: bw - 2, height: Math.max(1, Y(0) - Y(v)), fill: s.color, class: "bar-r", "data-key": s.key }, svg);
        r.addEventListener("pointermove", (e) => showTip(e, `<p class="cap">${esc(opts.xName || "")} ${esc(c)}</p><div><i style="background:${s.color}"></i><span>${esc(s.label)}</span><b>${fy(v)}</b></div>`));
        r.addEventListener("pointerleave", hideTip);
      });
    });
    if (document.body.dataset.focus) setFocusAgain();
  };
  redrawOnResize(el, draw);
  draw();
}


/**
 * Échelle verticale (classement Elo) : un point par joueur à sa vraie hauteur, les noms décalés en colonne
 * pour ne jamais se chevaucher, reliés à leur point. Survol : l'intervalle s'affiche en bande sur l'axe.
 * items : [{ key, label, value, low, high, color, anchor, detail }] ; opts.selected : clé mise en avant.
 */
export function scaleChart(el, opts) {
  const draw = () => {
    const items = [...opts.items].sort((a, b) => b.value - a.value);
    if (!items.length) return empty(el, opts.empty || "Pas de classement.");
    const W = Math.max(280, el.clientWidth);
    const LINE = 22; // hauteur d'une étiquette
    const H = Math.max(opts.height || 420, items.length * LINE + 30);
    const M = { top: 14, bottom: 14, left: 46 };
    const vals = items.flatMap((i) => [i.value, Number.isFinite(i.low) ? i.low : i.value, Number.isFinite(i.high) ? i.high : i.value]);
    const ticks = niceTicks(Math.min(...vals), Math.max(...vals), 6);
    const v0 = ticks[0];
    const v1 = ticks[ticks.length - 1];
    const Y = (v) => M.top + (1 - (v - v0) / (v1 - v0)) * (H - M.top - M.bottom);
    const f = opts.format || ((v) => num(v, 0));
    const ax = M.left + 18; // l'axe, où sont les points
    const lx = ax + 54; // début des étiquettes

    // Étiquettes : à la hauteur de leur point, puis écartées juste assez (ordre conservé)
    const ys = items.map((i) => Y(i.value));
    for (let i = 1; i < ys.length; i++) ys[i] = Math.max(ys[i], ys[i - 1] + LINE);
    const over = ys[ys.length - 1] - (H - M.bottom - LINE / 2);
    if (over > 0) {
      ys[ys.length - 1] -= over;
      for (let i = ys.length - 2; i >= 0; i--) ys[i] = Math.min(ys[i], ys[i + 1] - LINE);
    }

    el.innerHTML = "";
    const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "chart scale", role: "img", "aria-label": opts.aria || "" }, el);
    const grid = svgEl("g", { class: "grid" }, svg);
    for (const t of ticks) {
      svgEl("line", { x1: M.left, x2: W, y1: Y(t), y2: Y(t) }, grid);
      svgEl("text", { x: M.left - 8, y: Y(t) + 3.5, "text-anchor": "end" }, grid).textContent = f(t);
    }
    svgEl("line", { x1: ax, x2: ax, y1: M.top, y2: H - M.bottom, class: "axis" }, svg);
    const band = svgEl("rect", { x: ax - 9, width: 18, class: "band", visibility: "hidden" }, svg);
    const showBand = (it) => {
      if (!it || !Number.isFinite(it.low) || it.high - it.low < 0.5) return band.setAttribute("visibility", "hidden");
      band.setAttribute("y", Y(it.high));
      band.setAttribute("height", Math.max(2, Y(it.low) - Y(it.high)));
      band.setAttribute("fill", it.color);
      band.setAttribute("visibility", "visible");
    };

    items.forEach((it, i) => {
      const y = Y(it.value);
      const g = svgEl("g", { class: `step${it.key === opts.selected ? " sel" : ""}`, "data-key": it.key, tabindex: 0, role: "button", "aria-label": `${it.label} : ${f(it.value)}` }, svg);
      svgEl("path", { d: `M${ax + 8},${y} L${ax + 24},${y} L${lx - 10},${ys[i]} L${lx - 4},${ys[i]}`, class: "lead", stroke: it.color }, g);
      if (it.anchor) svgEl("path", { d: `M${ax},${y - 6} L${ax + 6},${y} L${ax},${y + 6} L${ax - 6},${y} Z`, fill: it.color, class: "pt" }, g);
      else svgEl("circle", { cx: ax, cy: y, r: 5, fill: it.color, class: "pt" }, g);
      svgEl("text", { x: lx, y: ys[i] + 4.5, class: "elo" }, g).textContent = f(it.value);
      const name = svgEl("text", { x: lx + 44, y: ys[i] + 4.5, class: "name" }, g);
      name.textContent = it.label;
      if (it.sub) {
        const s = svgEl("tspan", { class: "sub", dx: 8 }, name);
        s.textContent = it.sub;
      }
      svgEl("rect", { x: ax - 12, y: Math.min(y, ys[i]) - LINE / 2, width: W - ax + 12, height: Math.abs(ys[i] - y) + LINE, class: "hit" }, g);
      g.addEventListener("pointerenter", () => showBand(it));
      g.addEventListener("pointerleave", () => {
        showBand(items.find((x) => x.key === opts.selected));
        hideTip();
      });
      g.addEventListener("pointermove", (e) =>
        showTip(e, `<p class="cap">${esc(opts.caption || "")}</p><div><i style="background:${it.color}"></i><span>${esc(it.label)}</span><b>${f(it.value)}</b></div>${it.detail ? `<p class="tsub">${it.detail}</p>` : ""}`)
      );
      if (opts.onPick) {
        g.addEventListener("click", () => opts.onPick(it.key));
        g.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), opts.onPick(it.key)));
      }
    });
    showBand(items.find((x) => x.key === opts.selected));
    if (document.body.dataset.focus) setFocusAgain();
  };
  redrawOnResize(el, draw);
  draw();
}
