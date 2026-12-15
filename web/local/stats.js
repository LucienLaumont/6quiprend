// Bilans de manche et de partie, joueur par joueur (portage de server/assist_stats.py).

/** Instantané d'une manche : tours (cartes, rangées ramassées, conseil) et pénalités. */
export function roundRecord(game, events, history, scoresBefore, firstTurn, done) {
  const advice = new Map(history.map((h) => [h.turn, h]));
  const turns = [];
  for (const e of events) {
    if (e.type === "revealed") {
      const h = advice.get(e.turn + 1) || {};
      const cards = {};
      Object.keys(e.cards).map(Number).sort((a, b) => a - b).forEach((p) => (cards[String(p)] = e.cards[p]));
      turns.push({ turn: e.turn + 1, cards, taken: [], advised: h.advised ?? null, gap: h.gap ?? null });
    } else if (e.type === "taken" && turns.length) {
      turns[turns.length - 1].taken.push({ player: e.player, row: e.row, card: e.card, cards: [...e.taken], penalty: e.penalty, reason: e.reason });
    }
  }
  return {
    round: game.roundIndex + 1,
    first_turn: firstTurn + 1,
    scores_before: [...scoresBefore],
    penalties: [...game.roundPenalties],
    done,
    turns,
  };
}

const ranks = (values) => values.map((x) => 1 + values.filter((v) => v < x).length);
const round2 = (x) => Math.round(x * 100) / 100;

function adviceOf(turns) {
  const rated = turns.filter((t) => t.advised != null);
  const followed = rated.filter((t) => t.cards["0"] === t.advised);
  const gaps = rated.filter((t) => t.cards["0"] !== t.advised && t.gap != null).map((t) => t.gap);
  return { total: rated.length, followed: followed.length, gap: gaps.length ? round2(gaps.reduce((a, b) => a + b, 0)) : null, gap_known: gaps.length };
}

export function roundStats(rec, n) {
  const turns = rec.turns;
  const heads = [...rec.penalties];
  const rk = ranks(heads);
  const players = [];
  for (let p = 0; p < n; p++) {
    const perTurn = turns.map((turn) => turn.taken.filter((t) => t.player === p).reduce((s, t) => s + t.penalty, 0));
    const takes = turns.flatMap((turn) => turn.taken.filter((t) => t.player === p).map((t) => ({ ...t, turn: turn.turn })));
    let biggest = null;
    for (const t of takes) if (!biggest || t.penalty > biggest.penalty || (t.penalty === biggest.penalty && t.turn < biggest.turn)) biggest = t;
    players.push({
      player: p,
      heads: heads[p],
      total: rec.scores_before[p] + heads[p],
      rank: rk[p],
      takes: takes.length,
      sixth: takes.filter((t) => t.reason === "sixth").length,
      lowest: takes.filter((t) => t.reason === "lowest").length,
      biggest: biggest ? { penalty: biggest.penalty, turn: biggest.turn, card: biggest.card, row: biggest.row, reason: biggest.reason } : null,
      clean_turns: perTurn.filter((h) => h === 0).length,
      per_turn: perTurn,
      cards: turns.map((turn) => turn.cards[String(p)] ?? null),
    });
  }
  return {
    round: rec.round,
    done: rec.done,
    first_turn: rec.first_turn,
    turns: turns.map((t) => ({ turn: t.turn, advised: t.advised, gap: t.gap })),
    players,
    advice: adviceOf(turns),
  };
}

export function gameStats(records, n, scores) {
  const rounds = records.map((r) => roundStats(r, n));
  const done = rounds.filter((r) => r.done);
  const start = records.length ? records[0].scores_before : Array(n).fill(0);
  const timeline = [[...start], ...rounds.map((r) => r.players.map((p) => p.total))];
  const players = [];
  for (let p = 0; p < n; p++) {
    const mine = rounds.map((r) => r.players[p]);
    const byRound = mine.map((m) => m.heads);
    let biggest = null;
    rounds.forEach((r, i) => {
      const b = mine[i].biggest;
      if (b && (biggest === null || b.penalty > biggest.penalty)) biggest = { ...b, round: r.round };
    });
    players.push({
      player: p,
      score: scores[p],
      heads: byRound.reduce((a, b) => a + b, 0),
      by_round: byRound,
      avg: mine.length ? round2(byRound.reduce((a, b) => a + b, 0) / mine.length) : 0,
      best_round: byRound.length ? Math.min(...byRound) : null,
      worst_round: byRound.length ? Math.max(...byRound) : null,
      takes: mine.reduce((s, m) => s + m.takes, 0),
      sixth: mine.reduce((s, m) => s + m.sixth, 0),
      lowest: mine.reduce((s, m) => s + m.lowest, 0),
      biggest,
      clean_rounds: rounds.filter((r, i) => r.done && mine[i].heads === 0).length,
      round_wins: done.filter((r) => r.players[p].rank === 1).length,
      clean_turns: mine.reduce((s, m) => s + m.clean_turns, 0),
      turns: mine.reduce((s, m) => s + m.per_turn.length, 0),
    });
  }
  return {
    rounds_played: done.length,
    timeline,
    ranks: ranks([...scores]),
    players,
    advice: adviceOf(records.flatMap((r) => r.turns)),
  };
}
