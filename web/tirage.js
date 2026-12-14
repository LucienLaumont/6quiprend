// Tirage : rendu des cartes « pleine couleur » et petites aides partagées (voir tirage.css).
import { bullheads } from "/static/cards.js";

export { bullheads };

/** Tête dessinée pour Tirage (aucun visuel du jeu d'origine), viewBox 24 × 24. */
export const HEAD_PATH =
  "M7.4 9.2C4.6 9 2.9 7.3 2.3 4.5c1.5 1.3 3.3 2 5.4 2.1h8.6c2.1-.1 3.9-.8 5.4-2.1-.6 2.8-2.3 4.5-5.1 4.7l-1.1 8.1c-.3 2-1.6 3.4-3.5 3.4s-3.2-1.4-3.5-3.4z";

export const HEAT = ["#6a3fb5", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"];

/** Disposition des têtes, comme sur les vraies cartes : 5 = 3 + 2, 7 (le 55) = 4 + 3. */
export const headRows = (pen) => (pen === 5 ? [3, 2] : pen === 7 ? [4, 3] : [pen]);

const headSvg = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${HEAD_PATH}"/></svg>`;

/**
 * Une carte. size : nombre (échelle de la taille L, 1 = 112 × 160 px) ou "sm" (46 × 64 px, plateau).
 * Renvoie un élément <div class="tc">.
 */
export function tcard(n, { size = 1, state = "" } = {}) {
  const pen = bullheads(n);
  const d = document.createElement("div");
  d.className = `tc${size === "sm" ? " sm" : ""}${state ? " " + state : ""}`;
  d.dataset.pen = pen;
  d.dataset.card = n;
  d.setAttribute("role", "img");
  d.setAttribute("aria-label", `Carte ${n}, ${pen} tête${pen > 1 ? "s" : ""}`);
  const rows = headRows(pen);
  if (size === "sm") {
    d.innerHTML = `<b>${n}</b><span class="dots">${rows.map((k) => `<span>${"<i></i>".repeat(k)}</span>`).join("")}</span>`;
  } else {
    d.style.setProperty("--s", size);
    d.innerHTML =
      `<span class="ix">${n}</span><span class="ix b">${n}</span>` +
      `<span class="heads">${rows.map((k) => `<span>${headSvg.repeat(k)}</span>`).join("")}</span>` +
      `<span class="num">${n}</span>`;
  }
  return d;
}

/** Dos de carte (carte posée face cachée, avant la révélation). */
export function cardBack() {
  const d = document.createElement("div");
  d.className = "tc-back";
  d.setAttribute("aria-hidden", "true");
  return d;
}

/** Place vide ; sixth = la 6e place, celle qui ramasse la rangée. */
export function slot({ size = 1, sixth = false } = {}) {
  const d = document.createElement("div");
  d.className = `slot${sixth ? " sixth" : ""}`;
  d.style.setProperty("--s", size);
  if (sixth) d.innerHTML = "6ᵉ<br>ramasse";
  return d;
}

/** Générateur pseudo-aléatoire déterministe (mêmes nuages à chaque chargement). */
export function seeded(seed = 7) {
  let s = seed;
  return () => {
    s = (s * 9301 + 49297) % 233280;
    return s / 233280;
  };
}

/** Format français : 0.614 -> « 61,4 % ». */
export const pct = (v, d = 1) => `${(v * 100).toFixed(d).replace(".", ",")} %`;
export const nf = (v) => new Intl.NumberFormat("fr-FR").format(v).replace(/[  ]/g, " ");
