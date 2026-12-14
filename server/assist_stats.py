"""Statistiques de l'assistant : bilan d'une manche et d'une partie, joueur par joueur.

Tout part de ce que le joueur a saisi (cartes révélées, rangées ramassées) : les mains adverses
restent inconnues, mais chaque carte jouée et chaque tête ramassée est connue.
"""

from __future__ import annotations

from engine import CardsRevealed, RowTaken


def round_record(game, history: list[dict], scores_before: list[int], first_turn: int, done: bool) -> dict:
    """Instantané d'une manche : tours (cartes, rangées ramassées, conseil) et pénalités."""
    advice = {h["turn"]: h for h in history}
    turns: list[dict] = []
    for e in game.events:
        if isinstance(e, CardsRevealed):
            h = advice.get(e.turn + 1, {})
            turns.append({
                "turn": e.turn + 1,
                "cards": {str(p): c for p, c in sorted(e.cards.items())},
                "taken": [],
                "advised": h.get("advised"),
                "gap": h.get("gap"),
            })
        elif isinstance(e, RowTaken) and turns:
            turns[-1]["taken"].append({
                "player": e.player, "row": e.row, "card": e.card,
                "cards": list(e.taken), "penalty": e.penalty, "reason": e.reason,
            })
    return {
        "round": game.round_index + 1,
        "first_turn": first_turn + 1,
        "scores_before": list(scores_before),
        "penalties": list(game.round_penalties),
        "done": done,
        "turns": turns,
    }


def _ranks(values: list[int]) -> list[int]:
    """Rang de chacun (1 = le moins de têtes), ex aequo au même rang."""
    return [1 + sum(v < x for v in values) for x in values]


def _advice(turns: list[dict]) -> dict:
    rated = [t for t in turns if t.get("advised") is not None]
    followed = [t for t in rated if t["cards"].get("0") == t["advised"]]
    gaps = [t["gap"] for t in rated if t["cards"].get("0") != t["advised"] and t.get("gap") is not None]
    return {"total": len(rated), "followed": len(followed), "gap": round(sum(gaps), 2) if gaps else None, "gap_known": len(gaps)}


def round_stats(rec: dict, n: int) -> dict:
    turns = rec["turns"]
    heads = list(rec["penalties"])
    ranks = _ranks(heads)
    players = []
    for p in range(n):
        per_turn = [sum(t["penalty"] for t in turn["taken"] if t["player"] == p) for turn in turns]
        takes = [dict(t, turn=turn["turn"]) for turn in turns for t in turn["taken"] if t["player"] == p]
        biggest = max(takes, key=lambda t: (t["penalty"], -t["turn"]), default=None)
        played = [turn["cards"].get(str(p)) for turn in turns]
        players.append({
            "player": p,
            "heads": heads[p],
            "total": rec["scores_before"][p] + heads[p],
            "rank": ranks[p],
            "takes": len(takes),
            "sixth": sum(t["reason"] == "sixth" for t in takes),
            "lowest": sum(t["reason"] == "lowest" for t in takes),
            "biggest": {k: biggest[k] for k in ("penalty", "turn", "card", "row", "reason")} if biggest else None,
            "clean_turns": sum(h == 0 for h in per_turn),
            "per_turn": per_turn,
            "cards": played,
        })
    return {
        "round": rec["round"],
        "done": rec["done"],
        "first_turn": rec["first_turn"],
        "turns": [{"turn": t["turn"], "advised": t["advised"], "gap": t["gap"]} for t in turns],
        "players": players,
        "advice": _advice(turns),
    }


def game_stats(records: list[dict], n: int, scores: list[int]) -> dict:
    """Cumul sur les manches suivies, plus l'évolution des scores manche après manche."""
    rounds = [round_stats(r, n) for r in records]
    done = [r for r in rounds if r["done"]]
    start = records[0]["scores_before"] if records else [0] * n
    timeline = [list(start)] + [[p["total"] for p in r["players"]] for r in rounds]
    players = []
    for p in range(n):
        mine = [r["players"][p] for r in rounds]
        heads_by_round = [m["heads"] for m in mine]
        best = min(heads_by_round, default=None)
        worst = max(heads_by_round, default=None)
        biggest = None
        for r, m in zip(rounds, mine):
            b = m["biggest"]
            if b and (biggest is None or b["penalty"] > biggest["penalty"]):
                biggest = dict(b, round=r["round"])
        players.append({
            "player": p,
            "score": scores[p],
            "heads": sum(heads_by_round),
            "by_round": heads_by_round,
            "avg": round(sum(heads_by_round) / len(mine), 2) if mine else 0,
            "best_round": best,
            "worst_round": worst,
            "takes": sum(m["takes"] for m in mine),
            "sixth": sum(m["sixth"] for m in mine),
            "lowest": sum(m["lowest"] for m in mine),
            "biggest": biggest,
            "clean_rounds": sum(m["heads"] == 0 for r, m in zip(rounds, mine) if r["done"]),
            "round_wins": sum(r["players"][p]["rank"] == 1 for r in done),
            "clean_turns": sum(m["clean_turns"] for m in mine),
            "turns": sum(len(m["per_turn"]) for m in mine),
        })
    all_turns = [t for r in records for t in r["turns"]]
    return {
        "rounds_played": len(done),
        "timeline": timeline,
        "ranks": _ranks(list(scores)),
        "players": players,
        "advice": _advice(all_turns),
    }
