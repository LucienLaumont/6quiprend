// Cartes : pénalités et rendu (partagé par le jeu et l'assistant).

export function bullheads(c) {
  if (c === 55) return 7;
  if (c % 11 === 0) return 5;
  if (c % 10 === 0) return 3;
  if (c % 5 === 0) return 2;
  return 1;
}

export const rowPenalty = (row) => row.reduce((a, c) => a + bullheads(c), 0);

export function cardEl(c, { small = false, isNew = false } = {}) {
  const pen = bullheads(c);
  const d = document.createElement("div");
  d.className = `card${small ? " small" : ""}${isNew ? " new" : ""}`;
  d.dataset.pen = pen;
  d.dataset.card = c;
  d.setAttribute("aria-label", `Carte ${c}, ${pen} tête${pen > 1 ? "s" : ""}`);
  d.innerHTML = `<div class="band">${'<span class="pip"></span>'.repeat(pen)}</div><div class="num">${c}</div><div class="corner">${pen}</div>`;
  return d;
}

export function slotEl(danger) {
  const d = document.createElement("div");
  d.className = `card slot${danger ? " danger" : ""}`;
  return d;
}

/** Dos de carte (carte posée face cachée avant la révélation). */
export function cardBackEl({ small = false } = {}) {
  const d = document.createElement("div");
  d.className = `card back${small ? " small" : ""}`;
  d.setAttribute("aria-hidden", "true");
  return d;
}

/** Lit une liste de cartes saisie au clavier : « 3 17, 25;40 » -> [3, 17, 25, 40]. */
export function parseCards(text) {
  return (text.match(/\d+/g) || []).map(Number);
}
