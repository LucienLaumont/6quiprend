// Vitesse du Stratège JS et estimations sur des vues fournies (JSON) : node bench_search.mjs vues.json modele samples
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import path from "node:path";
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "..", "..");
const mod = (p) => import(pathToFileURL(path.join(root, "web", "local", p)).href);
const { Net } = await mod("net.js");
const { SearchAgent } = await mod("search.js");
const [views, model, samples] = [JSON.parse(readFileSync(process.argv[2], "utf8")), process.argv[3], +process.argv[4]];
const buf = readFileSync(model + ".bin");
const net = new Net(JSON.parse(readFileSync(model + ".json", "utf8")), buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const agent = new SearchAgent(net, { samples, top_k: 4, horizon: 3, seed: 7 });
const res = [];
const t = performance.now();
for (const v of views) res.push(agent.analyze({ ...v, seen: new Set(v.seen) }).map((a) => ({ card: a.card, value: a.value, std_err: a.std_err })));
const ms = (performance.now() - t) / views.length;
process.stdout.write(JSON.stringify({ ms, res }));
