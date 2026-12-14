// Graphiques SVG minimalistes : courbes (avec repère + infobulle au survol) et barres.

const NS = "http://www.w3.org/2000/svg";
const M = { top: 10, right: 16, bottom: 26, left: 44 };

let tooltipEl = null;
function tooltip() {
  if (!tooltipEl) {
    tooltipEl = document.createElement("div");
    tooltipEl.className = "tooltip";
    document.body.appendChild(tooltipEl);
  }
  return tooltipEl;
}

function showTooltip(evt, html) {
  const t = tooltip();
  t.innerHTML = html;
  t.style.display = "block";
  const pad = 14;
  // Pixels d'écran → pixels CSS : la page est zoomée (--zoom, style.css).
  const z = parseFloat(getComputedStyle(document.documentElement).zoom) || 1;
  const cx = evt.clientX / z;
  const cy = evt.clientY / z;
  let x = cx + pad;
  let y = cy + pad;
  const r = { width: t.offsetWidth, height: t.offsetHeight };
  if (x + r.width > window.innerWidth / z - 8) x = cx - r.width - pad;
  if (y + r.height > window.innerHeight / z - 8) y = cy - r.height - pad;
  t.style.left = `${x}px`;
  t.style.top = `${y}px`;
}

function hideTooltip() {
  if (tooltipEl) tooltipEl.style.display = "none";
}

function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function niceTicks(min, max, count = 4) {
  if (min === max) {
    const d = Math.abs(min) || 1;
    min -= d * 0.5;
    max += d * 0.5;
  }
  const span = max - min;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count + 0.5) || 10 * mag;
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(+v.toFixed(10));
  return { lo, hi, ticks };
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

/**
 * Courbes.
 * series : [{ name, color, points: [[x, y], ...], faint?: bool }]
 * options : { height, yFormat, xFormat, xTitle, refLines: [{ y, label }], includeZero }
 */
export function lineChart(container, series, options = {}) {
  const height = options.height || 200;
  const width = Math.max(container.clientWidth, 240);
  const yFormat = options.yFormat || ((v) => v.toFixed(2));
  const xFormat = options.xFormat || ((v) => `itération ${v}`);
  container.innerHTML = "";

  const all = series.flatMap((s) => s.points);
  if (!all.length) {
    container.innerHTML = `<div class="muted" style="height:${height}px;display:grid;place-items:center">Pas encore de données</div>`;
    return;
  }
  const xs = all.map((p) => p[0]);
  let ys = all.map((p) => p[1]);
  for (const r of options.refLines || []) ys = ys.concat([r.y]);
  if (options.includeZero) ys = ys.concat([0]);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const { lo, hi, ticks } = niceTicks(Math.min(...ys), Math.max(...ys));
  const iw = width - M.left - M.right;
  const ih = height - M.top - M.bottom;
  const sx = (x) => M.left + (xMax === xMin ? iw / 2 : ((x - xMin) / (xMax - xMin)) * iw);
  const sy = (y) => M.top + ih - ((y - lo) / (hi - lo)) * ih;

  const svg = el("svg", { width, height, role: "img" }, container);
  if (options.ariaLabel) svg.setAttribute("aria-label", options.ariaLabel);

  // Grille et axe Y
  for (const t of ticks) {
    el("line", { x1: M.left, x2: width - M.right, y1: sy(t), y2: sy(t), stroke: "var(--grid)", "stroke-width": 1 }, svg);
    const label = el("text", { x: M.left - 6, y: sy(t) + 4, "text-anchor": "end", "font-size": 11, fill: "var(--text-secondary)" }, svg);
    label.textContent = yFormat(t);
  }
  // Axe X
  el("line", { x1: M.left, x2: width - M.right, y1: M.top + ih, y2: M.top + ih, stroke: "var(--axis)" }, svg);
  const xt = niceTicks(xMin, xMax, Math.max(2, Math.floor(iw / 90))).ticks.filter((t) => t >= xMin && t <= xMax);
  for (const t of xt) {
    const label = el("text", { x: sx(t), y: height - 8, "text-anchor": "middle", "font-size": 11, fill: "var(--text-secondary)" }, svg);
    label.textContent = t;
  }

  // Lignes de référence
  for (const r of options.refLines || []) {
    el("line", { x1: M.left, x2: width - M.right, y1: sy(r.y), y2: sy(r.y), stroke: "var(--text-secondary)", "stroke-dasharray": "4 4", "stroke-width": 1 }, svg);
    if (r.label) {
      const t = el("text", { x: width - M.right - 4, y: sy(r.y) - 5, "text-anchor": "end", "font-size": 11, fill: "var(--text-secondary)" }, svg);
      t.textContent = r.label;
    }
  }

  // Courbes
  for (const s of series) {
    if (!s.points.length) continue;
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join("");
    el("path", {
      d,
      fill: "none",
      stroke: s.color,
      "stroke-width": s.faint ? 1 : 2,
      "stroke-opacity": s.faint ? 0.35 : 1,
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
    }, svg);
    if (s.points.length === 1 || s.markers) {
      for (const p of s.points) el("circle", { cx: sx(p[0]), cy: sy(p[1]), r: 3, fill: s.color }, svg);
    }
  }

  // Survol : repère vertical + points + infobulle
  const cross = el("line", { y1: M.top, y2: M.top + ih, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" }, svg);
  const dots = series.map((s) => el("circle", { r: 4, fill: s.color, stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" }, svg));
  const hit = el("rect", { x: M.left, y: M.top, width: iw, height: ih, fill: "transparent" }, svg);
  const shown = series.filter((s) => !s.hideInTooltip);
  hit.addEventListener("mousemove", (evt) => {
    const rect = svg.getBoundingClientRect();
    const px = ((evt.clientX - rect.left) * width) / rect.width; // le SVG peut être zoomé
    const x = xMin + ((px - M.left) / iw) * (xMax - xMin);
    let rows = "";
    let nearestX = null;
    series.forEach((s, i) => {
      if (!s.points.length) return;
      let best = s.points[0];
      for (const p of s.points) if (Math.abs(p[0] - x) < Math.abs(best[0] - x)) best = p;
      if (nearestX === null || Math.abs(best[0] - x) < Math.abs(nearestX - x)) nearestX = best[0];
      dots[i].setAttribute("cx", sx(best[0]));
      dots[i].setAttribute("cy", sy(best[1]));
      dots[i].setAttribute("visibility", s.faint ? "hidden" : "visible");
      if (shown.includes(s)) {
        rows += `<div class="t-row"><span class="sw" style="background:${s.color}"></span>${escapeHtml(s.name)}<span class="v">${yFormat(best[1])}</span></div>`;
      }
    });
    cross.setAttribute("x1", sx(nearestX));
    cross.setAttribute("x2", sx(nearestX));
    cross.setAttribute("visibility", "visible");
    showTooltip(evt, `<div class="t-title">${escapeHtml(xFormat(nearestX))}</div>${rows}`);
  });
  hit.addEventListener("mouseleave", () => {
    cross.setAttribute("visibility", "hidden");
    dots.forEach((d) => d.setAttribute("visibility", "hidden"));
    hideTooltip();
  });
}

/**
 * Intervalles de confiance (« forest plot ») : un point par ligne et sa barre d'erreur.
 * items : [{ label, value, ci, color, detail }]
 * options : { ref, refLabel, format, min, max }
 */
export function intervalChart(container, items, options = {}) {
  const rowH = 34;
  const labelW = Math.min(260, Math.max(140, ...items.map((i) => i.label.length * 7)));
  const width = Math.max(container.clientWidth, 320);
  const height = items.length * rowH + 34;
  const format = options.format || ((v) => v.toFixed(2));
  container.innerHTML = "";
  if (!items.length) return;
  let lo = Math.min(...items.map((i) => i.value - i.ci), options.ref ?? Infinity);
  let hi = Math.max(...items.map((i) => i.value + i.ci), options.ref ?? -Infinity);
  if (options.min !== undefined) lo = Math.min(lo, options.min);
  if (options.max !== undefined) hi = Math.max(hi, options.max);
  const t = niceTicks(lo, hi, Math.max(2, Math.floor((width - labelW) / 90)));
  const x0 = labelW + 10;
  const x1 = width - 16;
  const sx = (v) => x0 + ((v - t.lo) / (t.hi - t.lo)) * (x1 - x0);
  const svg = el("svg", { width, height, role: "img" }, container);
  for (const tick of t.ticks) {
    el("line", { x1: sx(tick), x2: sx(tick), y1: 4, y2: height - 24, stroke: "var(--grid)" }, svg);
    const tx = el("text", { x: sx(tick), y: height - 8, "text-anchor": "middle", "font-size": 11, fill: "var(--text-secondary)" }, svg);
    tx.textContent = format(tick);
  }
  if (options.ref !== undefined) {
    el("line", { x1: sx(options.ref), x2: sx(options.ref), y1: 4, y2: height - 24, stroke: "var(--text-secondary)", "stroke-dasharray": "4 4" }, svg);
    if (options.refLabel) {
      const tx = el("text", { x: sx(options.ref) + 4, y: 12, "font-size": 11, fill: "var(--text-secondary)" }, svg);
      tx.textContent = options.refLabel;
    }
  }
  items.forEach((it, i) => {
    const y = 20 + i * rowH;
    const label = el("text", { x: labelW, y: y + 4, "text-anchor": "end", "font-size": 12.5, fill: "var(--text-primary)" }, svg);
    label.textContent = it.label;
    const color = it.color || "var(--series-1)";
    el("line", { x1: sx(it.value - it.ci), x2: sx(it.value + it.ci), y1: y, y2: y, stroke: color, "stroke-width": 2, "stroke-linecap": "round" }, svg);
    for (const v of [it.value - it.ci, it.value + it.ci]) el("line", { x1: sx(v), x2: sx(v), y1: y - 5, y2: y + 5, stroke: color, "stroke-width": 2 }, svg);
    el("circle", { cx: sx(it.value), cy: y, r: 5, fill: color, stroke: "var(--surface-1)", "stroke-width": 2 }, svg);
    const hit = el("rect", { x: 0, y: y - rowH / 2, width, height: rowH, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (evt) =>
      showTooltip(evt, `<div class="t-title">${escapeHtml(it.label)}</div><div class="t-row">valeur<span class="v">${format(it.value)}</span></div><div class="t-row">IC 95 %<span class="v">${format(it.value - it.ci)} – ${format(it.value + it.ci)}</span></div>${it.detail ? `<div class="t-row" style="margin-top:4px">${escapeHtml(it.detail)}</div>` : ""}`)
    );
    hit.addEventListener("mouseleave", hideTooltip);
  });
}

/** Barres verticales. bars : [{ label, value, title }] */
export function barChart(container, bars, options = {}) {
  const height = options.height || 200;
  const width = Math.max(container.clientWidth, 240);
  const yFormat = options.yFormat || ((v) => v.toFixed(2));
  const color = options.color || "var(--series-1)";
  container.innerHTML = "";
  if (!bars.length) {
    container.innerHTML = `<div class="muted" style="height:${height}px;display:grid;place-items:center">Pas encore de données</div>`;
    return;
  }
  const { lo, hi, ticks } = niceTicks(0, Math.max(...bars.map((b) => b.value), 0.001));
  const iw = width - M.left - M.right;
  const ih = height - M.top - M.bottom;
  const sy = (y) => M.top + ih - ((y - lo) / (hi - lo)) * ih;
  const svg = el("svg", { width, height, role: "img" }, container);
  for (const t of ticks) {
    el("line", { x1: M.left, x2: width - M.right, y1: sy(t), y2: sy(t), stroke: "var(--grid)" }, svg);
    const label = el("text", { x: M.left - 6, y: sy(t) + 4, "text-anchor": "end", "font-size": 11, fill: "var(--text-secondary)" }, svg);
    label.textContent = yFormat(t);
  }
  const slot = iw / bars.length;
  const bw = Math.min(36, slot - 2); // 2px d'espace entre barres au minimum
  bars.forEach((b, i) => {
    const x = M.left + i * slot + (slot - bw) / 2;
    const y = sy(b.value);
    const h = Math.max(M.top + ih - y, 0);
    const r = Math.min(4, h / 2, bw / 2);
    // Barre aux coins supérieurs arrondis, ancrée sur l'axe
    const d = `M${x},${M.top + ih}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${M.top + ih}Z`;
    el("path", { d, fill: color }, svg);
    const label = el("text", { x: x + bw / 2, y: height - 8, "text-anchor": "middle", "font-size": 11, fill: "var(--text-secondary)" }, svg);
    label.textContent = b.label;
    const hit = el("rect", { x: M.left + i * slot, y: M.top, width: slot, height: ih, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (evt) =>
      showTooltip(evt, `<div class="t-title">${escapeHtml(b.title || b.label)}</div><div class="t-row">${escapeHtml(options.valueName || "valeur")}<span class="v">${yFormat(b.value)}</span></div>`)
    );
    hit.addEventListener("mouseleave", hideTooltip);
  });
  el("line", { x1: M.left, x2: width - M.right, y1: M.top + ih, y2: M.top + ih, stroke: "var(--axis)" }, svg);
}
