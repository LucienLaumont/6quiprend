// Essai du site statique dans un vrai navigateur (Edge ou Chrome sans fenêtre, piloté par CDP).
//   python -m pages.build --base /  &&  python -m http.server 8765 -d _site
//   node tests/js/site_smoke.mjs http://127.0.0.1:8765 [dossier-captures]
// Joue une manche contre 3 Stratèges avec conseils, vérifie la reprise après rechargement, l'assistant,
// et qu'aucune page ne lève d'erreur. Sort en code 1 au premier problème.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const SITE = process.argv[2] || "http://127.0.0.1:8765";
const SHOTS = process.argv[3] || null;
const PORT = 9339;
const BROWSERS = [
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
];
const exe = BROWSERS.find(existsSync);
if (!exe) throw new Error("Aucun navigateur trouvé");
const profile = mkdtempSync(join(tmpdir(), "site-smoke-"));
const browser = spawn(exe, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, "--window-size=1440,1000", "about:blank"], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target;
for (let i = 0; i < 50 && !target; i++) {
  try {
    target = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json();
  } catch {
    await sleep(200);
  }
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let nextId = 1;
const waiting = new Map();
const problems = [];
const listeners = [];
ws.onmessage = ({ data }) => {
  const msg = JSON.parse(data);
  if (msg.id && waiting.has(msg.id)) {
    waiting.get(msg.id)(msg);
    waiting.delete(msg.id);
  } else if (msg.method === "Runtime.exceptionThrown") problems.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
  else if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") problems.push(msg.params.args.map((a) => a.value ?? a.description).join(" "));
  else if (msg.method === "Log.entryAdded" && msg.params.entry.level === "error" && !/fonts\.g/.test(msg.params.entry.url || "")) problems.push(`${msg.params.entry.text} ${msg.params.entry.url || ""}`);
  for (const l of listeners) l(msg);
};
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  waiting.set(id, (m) => (m.error ? reject(new Error(`${method}: ${m.error.message}`)) : resolve(m.result)));
  ws.send(JSON.stringify({ id, method, params }));
});
async function evaluate(expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
async function open(path) {
  const loaded = new Promise((r) => listeners.push(function f(m) {
    if (m.method === "Page.loadEventFired") {
      listeners.splice(listeners.indexOf(f), 1);
      r();
    }
  }));
  await send("Page.navigate", { url: SITE + path });
  await loaded;
  await sleep(1500);
}
async function shot(name) {
  if (!SHOTS) return;
  const { data } = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(SHOTS, `${name}.png`), Buffer.from(data, "base64"));
}
function check(cond, msg) {
  if (!cond) {
    console.error(`ÉCHEC : ${msg}`);
    finish(1);
  }
}
function finish(code) {
  ws.close();
  browser.kill();
  process.exit(code);
}

await send("Page.enable");
await send("Runtime.enable");
await send("Log.enable");

for (const page of ["/", "/training/", "/evaluation/", "/assistant/", "/jouer/"]) {
  await open(page);
  await shot(page.replace(/\//g, "") || "accueil");
  check(!problems.length, `${page} : ${problems.join(" | ")}`);
  console.log(`page ${page} : ok`);
}

const api = `async (path, body) => {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok) throw new Error(r.status + " " + d.detail);
  return d;
}`;

const round = await evaluate(`(async () => {
  const api = ${api};
  const { agents } = await api("/api/agents");
  const stratege = agents.find((a) => a.startsWith("search:") && a.includes("cards-v2"));
  let S = await api("/api/games", { n_players: 4, mode: "reduced", target_score: 66, opponents: [stratege, stratege, stratege], advisor: stratege });
  const times = { hint: [], play: [] };
  let hints = 0, rowHints = 0;
  while (S.phase === "choose_cards" || S.phase === "choose_row") {
    let t = performance.now();
    const h = await api("/api/games/" + S.id + "/hint");
    times.hint.push(performance.now() - t);
    if (S.phase === "choose_row") {
      rowHints++;
      S = await api("/api/games/" + S.id + "/row", { row: h.best });
    } else {
      hints++;
      if (h.kind !== "search" || !S.hand.includes(h.best)) throw new Error("conseil invalide " + JSON.stringify(h));
      t = performance.now();
      S = await api("/api/games/" + S.id + "/play", { card: h.best });
      times.play.push(performance.now() - t);
    }
  }
  const stats = await api("/api/games/" + S.id + "/stats");
  return { id: S.id, phase: S.phase, scores: S.scores, hints, rowHints, stats, times,
           threads: Math.max(1, Math.min((navigator.hardwareConcurrency || 2) - 1, 4)) };
})()`);
const mean = (xs) => Math.round(xs.reduce((a, b) => a + b, 0) / xs.length);
console.log(`manche jouée : ${round.phase}, scores ${round.scores}, ${round.hints} conseils de carte + ${round.rowHints} de rangée ; `
  + `conseil ${mean(round.times.hint)} ms, tour des 3 Stratèges ${mean(round.times.play)} ms (${round.threads} threads)`);
check(round.phase === "round_over" || round.phase === "game_over", "la manche ne s'est pas terminée");
check(round.stats.rounds[0].advice.total === 10 && round.stats.rounds[0].advice.followed === 10, `bilan des conseils : ${JSON.stringify(round.stats.rounds[0].advice)}`);

// Reprise après rechargement (localStorage), puis manche suivante.
await open(`/jouer/?partie=${round.id}`);
await shot("jouer-reprise");
const resumed = await evaluate(`(async () => { const api = ${api};
  const S = await api("/api/games/${round.id}");
  const N = S.phase === "round_over" ? await api("/api/games/${round.id}/next-round", {}) : S;
  return { phase: N.phase, round: N.round, hand: N.hand.length, scores: N.scores };
})()`);
console.log(`reprise : manche ${resumed.round}, ${resumed.hand} cartes en main, scores ${resumed.scores}`);
check(resumed.scores.join() === round.scores.join(), "scores perdus au rechargement");
check(round.phase === "game_over" || (resumed.round === 2 && resumed.hand === 10), "manche suivante absente");

// Assistant : une donne saisie, un conseil du Stratège, un tour, un bilan.
const assist = await evaluate(`(async () => { const api = ${api};
  const { agents } = await api("/api/agents");
  const advisor = agents.find((a) => a.startsWith("search:"));
  let S = await api("/api/assist", { n_players: 4, mode: "reduced", target_score: 66, advisor });
  S = await api("/api/assist/" + S.id + "/round", { hand: [1, 5, 9, 13, 17, 21, 25, 29, 33, 37], rows: [10, 20, 30, 40] });
  const s = await api("/api/assist/" + S.id + "/suggest");
  S = await api("/api/assist/" + S.id + "/turn", { my_card: s.best, others: { 1: 2, 2: 41, 3: 42 }, advised: s.best, gap: null });
  while (S.phase === "choose_row") S = await api("/api/assist/" + S.id + "/row", { row: 0 });
  let err = null;
  try { await api("/api/assist/" + S.id + "/turn", { my_card: 99, others: { 1: 3, 2: 4, 3: 6 } }); } catch (e) { err = e.message; }
  const st = await api("/api/assist/" + S.id + "/stats");
  return { best: s.best, kind: s.kind, n: s.cards.length, turn: S.turn, unseen: S.unseen, err, advice: st.game.advice };
})()`);
console.log(`assistant : conseil ${assist.best} (${assist.kind}, ${assist.n} candidates), tour ${assist.turn}, ${assist.unseen} cartes inconnues, erreur attendue « ${assist.err} »`);
check(assist.kind === "search" && assist.turn === 1 && assist.err?.startsWith("400"), "assistant incohérent");
check(!problems.length, problems.join(" | "));
console.log("tout est bon");
finish(0);
