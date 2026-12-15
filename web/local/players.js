// Création des joueurs à partir de leur spécification (mêmes noms que le serveur Python).
import { CountingAgent, RandomAgent, SmallestGapAgent } from "./agents.js";
import { Net } from "./net.js";
import { RLAgent, SearchAgent } from "./search.js";

const nets = new Map();

/** Nom du modèle d'une spécification « rl:checkpoints/<nom>/best.pt » ou « search:... ». */
export const modelOf = (spec) => /checkpoints\/([^/]+)\//.exec(spec)?.[1] ?? null;

export function loadNet(name, base) {
  if (!nets.has(name)) nets.set(name, Net.load(new URL(`models/${name}`, base).href));
  return nets.get(name);
}

export async function makePlayer(spec, base, seed = 0) {
  if (spec === "random") return new RandomAgent(seed);
  if (spec === "smallest_gap") return new SmallestGapAgent();
  if (spec === "counting") return new CountingAgent();
  const name = modelOf(spec);
  if (!name) throw new Error(`Joueur inconnu : ${spec}`);
  const net = await loadNet(name, base);
  if (spec.startsWith("rl:")) return new RLAgent(net);
  if (spec.startsWith("search:")) {
    const params = Object.fromEntries(new URLSearchParams(spec.split("?")[1] || ""));
    const num = (k, d) => (params[k] !== undefined ? Number(params[k]) : d);
    return new SearchAgent(net, { samples: num("samples", 32), top_k: num("top_k", 5), horizon: num("horizon", 3), margin: num("margin", 0), seed: (Math.random() * 2 ** 32) >>> 0 });
  }
  throw new Error(`Joueur inconnu : ${spec}`);
}
