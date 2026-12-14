// Tirage : page d'accueil. Anime la scène du conseil, dessine les bandeaux des modules
// et lit leurs chiffres en direct (/api/agents, /api/runs, /api/reports).
import { tcard, slot, HEAD_PATH, HEAT, seeded, pct, nf } from "/static/tirage.js";

const $ = (id) => document.getElementById(id);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const getJSON = (url) => fetch(url).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${url} : ${r.status}`))));
const set = (id, text) => { const el = $(id); if (el) el.textContent = text; };

// ---- la scène : une main, le conseiller tire 32 mains adverses autour de la carte qu'il retiendra
const HAND = [12, 19, 35, 41, 44];
const ADVISED = 35;
const SAMPLES = 32;

function cloudDots(layer, target, n, rnd, { spread = 1, size = 5 } = {}) {
  const cx = target.offsetLeft + target.offsetWidth / 2;
  const cy = target.offsetTop + target.offsetHeight / 2;
  const rx = target.offsetWidth * 0.95 * spread, ry = target.offsetHeight * 0.72 * spread;
  const dots = [];
  for (let i = 0; i < n; i++) {
    const a = rnd() * Math.PI * 2, r = 0.62 + rnd() * 0.45;
    const s = 2 + rnd() * size;
    const d = document.createElement("i");
    d.style.cssText = `left:${(cx + Math.cos(a) * rx * r - s / 2).toFixed(1)}px;top:${(cy + Math.sin(a) * ry * r - s / 2).toFixed(1)}px;` +
      `width:${s.toFixed(1)}px;height:${s.toFixed(1)}px;background:${HEAT[Math.floor(rnd() * 3)]};--o:${(0.45 + rnd() * 0.55).toFixed(2)}`;
    layer.append(d);
    dots.push(d);
  }
  return dots;
}

function scene() {
  const hand = $("hand");
  const layer = document.createElement("div");
  layer.className = "cloud-layer";
  hand.append(layer);
  const cards = HAND.map((n) => tcard(n, { size: 0.6 }));
  hand.append(...cards);
  const target = cards[HAND.indexOf(ADVISED)];
  // une salve de points par tirage : chaque main adverse imaginée laisse sa trace autour de la carte
  const dots = cloudDots(layer, target, SAMPLES * 2, seeded(11));
  const finish = () => {
    target.classList.add("advised");
    hand.classList.add("done");
    $("scene-msg").innerHTML = `<b>Le conseiller joue le ${ADVISED}</b> : sur ${SAMPLES} mains imaginées, c'est la carte qui coûte le moins de têtes.`;
  };
  if (reduced) {
    dots.forEach((d) => d.classList.add("on"));
    finish();
    return;
  }
  let k = 0;
  const timer = setInterval(() => {
    dots[2 * k]?.classList.add("on");
    dots[2 * k + 1]?.classList.add("on");
    k += 1;
    $("scene-msg").textContent = `Tirage ${k} / ${SAMPLES}…`;
    if (k >= SAMPLES) {
      clearInterval(timer);
      setTimeout(finish, 250);
    }
  }, 70);
}

function keyGlyphs() {
  $("key-heads").innerHTML = `<svg viewBox="0 0 24 24"><path d="${HEAD_PATH}"/></svg>`.repeat(2);
  const rnd = seeded(3);
  $("key-cloud").innerHTML = Array.from({ length: 14 }, () =>
    `<i style="left:${(8 + rnd() * 56).toFixed(0)}px;top:${(5 + rnd() * 18).toFixed(0)}px;background:${HEAT[Math.floor(rnd() * 4)]}"></i>`).join("");
}

// ---- bandeaux des modules
function bandPlay() {
  const band = $("band-play");
  const label = document.createElement("span");
  label.className = "cap row-label";
  label.textContent = "R2";
  band.append(label, ...[17, 20, 24, 26, 29].map((n) => tcard(n, { size: 0.38 })), slot({ size: 0.38, sixth: true }));
}

function bandAssist() {
  const band = $("band-assist");
  const wrap = document.createElement("div");
  wrap.className = "hand";
  wrap.style.padding = "0";
  const layer = document.createElement("div");
  layer.className = "cloud-layer";
  const cards = [12, 19, 35, 44].map((n) => tcard(n, { size: 0.42 }));
  wrap.append(layer, ...cards);
  band.append(wrap);
  const target = cards[2];
  target.classList.add("advised");
  cloudDots(layer, target, 26, seeded(5), { spread: 0.9, size: 3 }).forEach((d) => d.classList.add("on"));
}

const STATUS = { running: "en cours", done: "terminé", stopped: "arrêté", stale: "interrompu" };

async function bandTrain() {
  const band = $("band-train");
  try {
    const { runs } = await getJSON("/api/runs");
    set("k-runs", nf(runs.length));
    if (!runs.length) { band.innerHTML = `<span class="band-msg cap">Aucun entraînement</span>`; return; }
    const run = runs[0];
    set("train-kicker", `Dernier : ${run.name} · ${STATUS[run.status] || run.status}`);
    const { rows } = await getJSON(`/api/runs/${encodeURIComponent(run.name)}/metrics`);
    set("k-iters", nf(rows.length));
    const win = rows.some((r) => typeof r.eval_win === "number");
    const pts = rows
      .map((r) => [r.iteration, win ? r.eval_win : r.eval_gap])
      .filter(([x, y]) => typeof x === "number" && typeof y === "number");
    if (pts.length < 2) { band.innerHTML = `<span class="band-msg cap">Pas encore de mesure</span>`; return; }
    const W = 500, H = 128, P = 14;
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const y0 = Math.min(...ys), y1 = Math.max(...ys);
    const sx = (x) => P + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * P);
    const sy = (y) => H - P - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * P - 18);
    const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)} ${sy(y).toFixed(1)}`).join("");
    const area = `${line}L${sx(x1).toFixed(1)} ${H - P}L${sx(x0).toFixed(1)} ${H - P}Z`;
    const last = ys[ys.length - 1];
    const lastText = win ? pct(last) : `${last > 0 ? "+" : ""}${last.toFixed(2).replace(".", ",")}`;
    band.innerHTML =
      `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">` +
      `<path class="gd" d="M${P} ${H - P}H${W - P}"/><path class="ar" d="${area}"/><path class="ln" d="${line}"/></svg>` +
      `<span class="band-note cap">${win ? "Victoires en validation" : "Écart de points vs counting"} · dernière mesure ${lastText}</span>`;
  } catch (e) {
    band.innerHTML = `<span class="band-msg cap">Données indisponibles</span>`;
    console.warn(e);
  }
}

function label(spec) {
  if (!spec) return "—";
  if (spec.startsWith("search:")) return "Conseiller";
  if (spec.startsWith("rl:")) return "Réseau seul";
  return spec;
}

async function bandEval() {
  const band = $("band-eval");
  try {
    const { reports } = await getJSON("/api/reports");
    set("k-reports", nf(reports.length));
    let rep = null, res = null;
    for (const r of reports.slice(0, 6)) {
      const full = await getJSON(`/api/reports/${encodeURIComponent(r.name)}`);
      const found = (full.results || []).find((x) => x.baseline && x.win_rate);
      if (found) { rep = full; res = found; break; }
    }
    if (!res) { band.innerHTML = `<span class="band-msg cap">Aucune comparaison</span>`; return; }
    set("k-win", pct(res.win_rate.mean));
    const lo = 0.2, hi = 0.7;
    const pos = (v) => `${(Math.max(0, Math.min(1, (v - lo) / (hi - lo))) * 100).toFixed(1)}%`;
    const row = (name, wr, c) =>
      `<div class="ci-row" style="--c:${c}"><span>${name}</span><span class="ci-track">` +
      `<span class="chance" style="left:${pos(res.chance_win_rate ?? 0.25)}"></span>` +
      `<span class="bar" style="left:${pos(wr.mean - wr.ci95)};width:calc(${pos(wr.mean + wr.ci95)} - ${pos(wr.mean - wr.ci95)})"></span>` +
      `<span class="pt" style="left:${pos(wr.mean)}"></span></span>` +
      `<span class="v">${pct(wr.mean)} ± ${(wr.ci95 * 100).toFixed(1).replace(".", ",")}</span></div>`;
    band.innerHTML =
      `<div class="ci">${row(label(rep.candidate), res.win_rate, "var(--accent)")}${row(label(rep.baseline), res.baseline.win_rate, "var(--ink2)")}</div>` +
      `<span class="band-note cap">${rep.name} · hasard ${pct(res.chance_win_rate ?? 0.25, 0)}</span>`;
    band.style.paddingTop = "18px";
  } catch (e) {
    band.innerHTML = `<span class="band-msg cap">Données indisponibles</span>`;
    console.warn(e);
  }
}

async function agents() {
  try {
    const { agents: list } = await getJSON("/api/agents");
    set("k-agents", nf(list.length));
    const search = list.find((a) => a.startsWith("search:"));
    if (search) {
      const [path, query = ""] = search.slice(7).split("?");
      const q = new URLSearchParams(query);
      set("k-samples", q.get("samples") || "—");
      set("k-horizon", q.get("horizon") || "—");
      set("model-chip", `Dernier modèle : ${path.split("/").slice(-2, -1)[0]}`);
    }
  } catch (e) {
    console.warn(e);
  }
}

keyGlyphs();
bandPlay();
bandAssist();
// la scène se mesure après le chargement des polices (positions des cartes)
(document.fonts?.ready ?? Promise.resolve()).then(scene);
agents();
bandTrain();
bandEval();
