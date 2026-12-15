// Site statique (GitHub Pages) : il n'y a pas de serveur. Ce module, chargé avant les scripts de
// page, répond lui-même aux appels fetch("/api/...") : les parties sont calculées dans le navigateur
// (server.js), le suivi des entraînements, les rapports et le classement sont des fichiers figés
// (data/, produits par python -m pages.build).

const DATA = new URL("../../data/", import.meta.url);
const realFetch = window.fetch.bind(window);

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const cache = new Map();
async function file(name) {
  if (!cache.has(name)) {
    cache.set(name, realFetch(new URL(name, DATA)).then((r) => (r.ok ? r.json() : null)));
  }
  return cache.get(name);
}

async function staticRoute(path, query) {
  let m;
  if (path === "/api/runs") return (await file("runs.json")) ?? { runs: [] };
  if ((m = /^\/api\/runs\/([\w.-]+)\/metrics$/.exec(path))) {
    const run = await file(`runs/${m[1]}.json`);
    if (!run) throw Object.assign(new Error("Entraînement introuvable"), { status: 404 });
    const since = Number(query.get("since") || 0);
    return { info: run.info, rows: run.rows.slice(since), next: run.rows.length };
  }
  if (path === "/api/reports") return (await file("reports.json")) ?? { reports: [] };
  if ((m = /^\/api\/reports\/([\w.-]+)$/.exec(path))) {
    const report = await file(`reports/${m[1]}.json`);
    if (!report) throw Object.assign(new Error("Rapport introuvable"), { status: 404 });
    return report;
  }
  if (path === "/api/ladder") return (await file("ladder.json")) ?? { boards: [], players: {} };
  return null;
}

let server = null; // chargé à la première partie seulement (pages de suivi : inutile)

async function route(method, path, query, body) {
  if (method === "GET") {
    const out = await staticRoute(path, query);
    if (out) return out;
  }
  server ??= import("./server.js");
  const out = await (await server).handle(method, path, body);
  if (out === null) throw Object.assign(new Error("Not Found"), { status: 404 });
  return out;
}

window.fetch = async (input, init = {}) => {
  const raw = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  const url = new URL(raw, location.href);
  const at = url.pathname.indexOf("/api/");
  if (url.origin !== location.origin || at < 0) return realFetch(input, init);
  const path = url.pathname.slice(at);
  const method = (init.method || "GET").toUpperCase();
  let body = null;
  if (init.body) {
    try {
      body = JSON.parse(init.body);
    } catch {
      return json({ detail: "Saisie invalide" }, 422);
    }
  }
  try {
    return json(await route(method, path, url.searchParams, body));
  } catch (e) {
    const status = e.status || 500;
    if (status === 500) console.error(e);
    return json({ detail: e.message || String(e) }, status);
  }
};
