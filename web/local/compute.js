// Thread de calcul : décisions des joueurs (le Stratège surtout), hors du fil de la page.
import { makePlayer } from "./players.js";

const DATA = new URL("../../data/", import.meta.url);
const players = new Map();
const player = (spec) => {
  if (!players.has(spec)) players.set(spec, makePlayer(spec, DATA, (Math.random() * 2 ** 32) >>> 0));
  return players.get(spec);
};

self.onmessage = async ({ data }) => {
  const { id, spec, method, view, args } = data;
  try {
    const p = await player(spec);
    let result;
    if (method === "chooseCard") result = p.chooseCard(view);
    else if (method === "chooseRow") result = p.chooseRow(view);
    else if (method === "actionProbs") result = [...p.actionProbs(view).entries()];
    else if (method === "cardCosts") result = [...p.cardCosts(view).entries()];
    else if (method === "candidates") {
      const { prior, candidates } = p.candidates(view);
      result = { prior: [...prior.entries()], candidates, samples: p.samples, rewardScale: p.rewardScale, margin: p.margin, reward: p.reward };
    } else if (method === "returns") result = p.returns(view, args.candidates, args.samples);
    else throw new Error(`Méthode inconnue : ${method}`);
    self.postMessage({ id, result });
  } catch (e) {
    self.postMessage({ id, error: String(e?.message || e) });
  }
};
