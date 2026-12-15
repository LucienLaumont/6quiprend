// Harnais des tests croisés : lit une tâche JSON, calcule avec les modules de web/local, écrit le résultat.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "..", "..");
const mod = (p) => import(pathToFileURL(path.join(root, "web", "local", p)).href);
const { Game } = await mod("engine.js");
const { CountingAgent, SmallestGapAgent, cheapestRow } = await mod("agents.js");
const { Net } = await mod("net.js");

const task = JSON.parse(readFileSync(process.argv[2], "utf8"));
const asView = (v) => ({ ...v, seen: new Set(v.seen) });
const out = {};

if (task.rounds) {
  out.rounds = task.rounds.map((r) => {
    const g = Game.fromState(r.config, r.hands, r.rows, r.seen, r.scores, r.round_penalties, r.turn, r.round_index);
    let rowIdx = 0;
    for (const choices of r.turns) {
      g.submitCards(choices);
      while (g.phase === "choose_row") g.chooseRow(g.pending.player, r.row_choices[rowIdx++]);
    }
    return { events: g.events, scores: g.scores, phase: g.phase, history: g.history };
  });
}
if (task.views) {
  const counting = new CountingAgent();
  const gap = new SmallestGapAgent();
  out.agents = task.views.map((v0) => {
    const v = asView(v0);
    if (v.pending_card != null) return { row: cheapestRow(v) };
    return { counting: counting.chooseCard(v), smallest_gap: gap.chooseCard(v), costs: Object.fromEntries(counting.cardCosts(v)) };
  });
}
if (task.model) {
  const manifest = JSON.parse(readFileSync(task.model + ".json", "utf8"));
  const buf = readFileSync(task.model + ".bin");
  const net = new Net(manifest, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  out.net = task.views.map((v0) => {
    const o = net.forward(asView(v0));
    return { cards: Object.fromEntries(o.cards), rows: o.rows, value: o.value };
  });
}
process.stdout.write(JSON.stringify(out));
