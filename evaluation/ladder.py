"""Classement Elo d'un pool de joueurs figés (format duplicate, tables mixtes).

Principe :
- on inscrit des joueurs (un nom -> une spécification : `counting`, `rl:...`, `search:...`) ;
- un match = une donne jouée par une table de n joueurs distincts du pool, rejouée n fois en
  faisant tourner les places (chaque joueur occupe chaque siège : la chance de la donne s'annule) ;
- chaque partie se décompose en duels « qui finit devant qui » (égalité = moitié) ;
- les classements sont ajustés par Bradley-Terry sur TOUTES les parties (l'Elo statistique :
  P(i finit devant j) = 1 / (1 + 10^((Rj - Ri) / 400))), indépendamment de l'ordre des parties ;
- `counting` (s'il est inscrit) est l'ancre à 1000 points : il ne change jamais, donc l'échelle non plus ;
- intervalles de confiance à 95 % par rééchantillonnage des donnes (bootstrap).

Ce classement ne plafonne pas : une nouvelle version est comparée à toutes les anciennes et
aux joueurs à règles fixes, sur une seule échelle.

Fichiers (reports/classement/) :
    joueurs.json        nom -> spécification
    parties.jsonl       une ligne par partie (mode, joueurs par siège, scores, donne)
    classement.json     dernier classement calculé (lu par le serveur)

Exemples :
    python -m evaluation.ladder add counting counting
    python -m evaluation.ladder add conseiller-v2 "search:checkpoints/cards-v2/best.pt?device=cuda"
    python -m evaluation.ladder play --deals 20                 # toutes les tables possibles
    python -m evaluation.ladder play --deals 20 --focus conseiller-v2   # tables où il figure
    python -m evaluation.ladder show
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LADDER_SEED = 7_000_000  # donnes réservées au classement (≠ test 1 000 000, ≠ validation 5 et 6 millions)
ANCHOR = "counting"
ANCHOR_RATING = 1000.0
DIR = Path("reports") / "classement"


# --- Stockage ---------------------------------------------------------------------------------


def _players_path(root: Path) -> Path:
    return root / "joueurs.json"


def load_players(root: Path = DIR) -> dict[str, str]:
    path = _players_path(root)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def add_player(name: str, spec: str, root: Path = DIR) -> None:
    players = load_players(root)
    if name in players and players[name] != spec:
        raise ValueError(f"{name} est déjà inscrit avec une autre spécification : {players[name]}")
    players[name] = spec
    root.mkdir(parents=True, exist_ok=True)
    _players_path(root).write_text(json.dumps(players, indent=2), encoding="utf-8")


def load_games(root: Path = DIR) -> list[dict]:
    path = root / "parties.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_games(games: list[dict], root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "parties.jsonl").open("a", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")


# --- Matchs -------------------------------------------------------------------------------------


def tables_for(names: list[str], n_players: int, focus: str | None = None,
               max_tables: int | None = None, rng: random.Random | None = None) -> list[tuple[str, ...]]:
    """Tables de n joueurs distincts : toutes les combinaisons (contenant `focus` s'il est donné),
    tirées au hasard si elles dépassent max_tables."""
    if len(names) < n_players:
        raise ValueError(f"Il faut au moins {n_players} joueurs inscrits ({len(names)} actuellement)")
    combos = [c for c in itertools.combinations(sorted(names), n_players) if focus is None or focus in c]
    if not combos:
        raise ValueError(f"Joueur inconnu : {focus}")
    if max_tables is not None and len(combos) > max_tables:
        combos = (rng or random.Random(0)).sample(combos, max_tables)
    return combos


def play(names: list[str] | None = None, mode: str = "reduced", deals: int = 20, n_players: int = 4,
         target: int = 66, focus: str | None = None, max_tables: int | None = None,
         root: Path = DIR, log=print) -> list[dict]:
    """Joue `deals` nouvelles donnes pour chaque table, toutes les parties en même temps (lockstep)."""
    from agents import make_agent
    from arena import play_games_lockstep
    from engine import DeckMode, GameConfig

    players = load_players(root)
    names = names or sorted(players)
    unknown = [n for n in names if n not in players]
    if unknown:
        raise ValueError(f"Joueurs non inscrits : {', '.join(unknown)}")
    past = load_games(root)
    first_deal = max((g["deal"] for g in past), default=LADDER_SEED - 1) + 1
    combos = tables_for(names, n_players, focus, max_tables, random.Random(first_deal))
    agents = {n: make_agent(players[n], seed=0) for n in {x for c in combos for x in c}}
    config = GameConfig(n_players=n_players, mode=DeckMode(mode), target_score=target)

    tables, meta = [], []
    for d in range(deals):
        deal = first_deal + d
        for combo in combos:
            for shift in range(n_players):  # chaque joueur occupe chaque siège
                seats = combo[shift:] + combo[:shift]
                tables.append((config, [agents[s] for s in seats], deal))
                meta.append((deal, seats))
    log(f"{len(combos)} table(s) × {deals} donne(s) × {n_players} places = {len(tables)} parties ({mode})")
    start = time.perf_counter()
    games = play_games_lockstep(tables)
    created = time.strftime("%Y-%m-%d %H:%M:%S")
    records = [
        {"mode": mode, "n_players": n_players, "target": target, "deal": deal, "seats": list(seats),
         "scores": list(g.scores), "created": created}
        for (deal, seats), g in zip(meta, games)
    ]
    _append_games(records, root)
    log(f"{len(records)} parties en {time.perf_counter() - start:.0f} s")
    return records


# --- Classement ---------------------------------------------------------------------------------


def pairwise(games: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(noms, W, N) : W[i, j] = duels gagnés par i contre j (égalité = 1/2), N[i, j] = duels joués."""
    names = sorted({s for g in games for s in g["seats"]})
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    W = np.zeros((k, k))
    N = np.zeros((k, k))
    for g in games:
        seats, scores = g["seats"], g["scores"]
        for a in range(len(seats)):
            for b in range(a + 1, len(seats)):
                i, j = idx[seats[a]], idx[seats[b]]
                w = 1.0 if scores[a] < scores[b] else 0.5 if scores[a] == scores[b] else 0.0
                W[i, j] += w
                W[j, i] += 1.0 - w
                N[i, j] += 1
                N[j, i] += 1
    return names, W, N


def bradley_terry(W: np.ndarray, N: np.ndarray, prior: float = 1.0, iters: int = 2000) -> np.ndarray:
    """Forces (échelle Elo, moyenne 0) par l'algorithme MM de Hunter.

    `prior` : duels fictifs à égalité entre chaque paire de joueurs qui se sont affrontés,
    pour rester défini même si un joueur gagne (ou perd) tous ses duels ; négligeable dès
    quelques dizaines de parties.
    """
    k = len(W)
    met = N > 0
    W = W + prior / 2 * met
    N = N + prior * met
    wins = W.sum(1)
    p = np.ones(k)
    for _ in range(iters):
        denom = (N / (p[:, None] + p[None, :])).sum(1)
        new = np.where(denom > 0, wins / np.maximum(denom, 1e-12), p)
        new /= np.exp(np.log(new).mean())
        if np.max(np.abs(new - p)) < 1e-10:
            p = new
            break
        p = new
    r = 400 * np.log10(p)
    return r - r.mean()


@dataclass
class Rating:
    name: str
    rating: float
    low: float
    high: float
    games: int
    win_rate: float  # part de victoires (égalités partagées) dans ses parties
    duel_rate: float  # part des duels gagnés (finir devant un adversaire de la table)


def _anchor(ratings: np.ndarray, names: list[str]) -> np.ndarray:
    shift = ANCHOR_RATING - (ratings[names.index(ANCHOR)] if ANCHOR in names else 0.0)
    return ratings + shift


def compute(games: list[dict], bootstrap: int = 200, seed: int = 0) -> tuple[list[Rating], dict]:
    """Classement (trié du plus fort au plus faible) et matrice des duels."""
    names, W, N = pairwise(games)
    if not names:
        return [], {}
    point = _anchor(bradley_terry(W, N), names)
    # Bootstrap par donne : les parties d'une même donne (places tournantes) restent ensemble.
    by_deal: dict[int, list[dict]] = defaultdict(list)
    for g in games:
        by_deal[g["deal"]].append(g)
    deals = list(by_deal)
    rng = random.Random(seed)
    samples = []
    for _ in range(bootstrap if len(deals) > 1 else 0):
        pick = [g for d in rng.choices(deals, k=len(deals)) for g in by_deal[d]]
        n2, W2, N2 = pairwise(pick)
        r2 = _anchor(bradley_terry(W2, N2), n2)
        samples.append([r2[n2.index(n)] if n in n2 else np.nan for n in names])
    arr = np.array(samples) if samples else np.full((1, len(names)), np.nan)

    played = defaultdict(int)
    won = defaultdict(float)
    for g in games:
        best = min(g["scores"])
        winners = [s for s, sc in zip(g["seats"], g["scores"]) if sc == best]
        for s in g["seats"]:
            played[s] += 1
            if s in winners:
                won[s] += 1 / len(winners)
    out = []
    for i, n in enumerate(names):
        col = arr[:, i][~np.isnan(arr[:, i])]
        low, high = (np.percentile(col, 2.5), np.percentile(col, 97.5)) if len(col) else (math.nan, math.nan)
        out.append(Rating(n, float(point[i]), float(low), float(high), played[n], won[n] / played[n],
                          float(W[i].sum() / N[i].sum())))
    out.sort(key=lambda r: r.rating, reverse=True)
    duels = {a: {b: {"won": float(W[i, j]), "played": int(N[i, j])} for j, b in enumerate(names) if N[i, j]}
             for i, a in enumerate(names)}
    return out, duels


def build_report(root: Path = DIR, bootstrap: int = 200) -> dict:
    """Classement par (mode, nombre de joueurs), écrit dans classement.json."""
    games = load_games(root)
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for g in games:
        groups[(g["mode"], g["n_players"])].append(g)
    players = load_players(root)
    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "anchor": ANCHOR, "anchor_rating": ANCHOR_RATING,
              "players": players, "boards": []}
    for (mode, n), gs in sorted(groups.items()):
        ratings, duels = compute(gs, bootstrap=bootstrap)
        report["boards"].append({
            "mode": mode, "n_players": n, "games": len(gs), "deals": len({g["deal"] for g in gs}),
            "chance_win": 1 / n,
            "ratings": [r.__dict__ for r in ratings],
            "duels": duels,
        })
    root.mkdir(parents=True, exist_ok=True)
    (root / "classement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_board(board: dict) -> str:
    lines = [f"Classement · {board['mode']} · {board['n_players']} joueurs · {board['games']} parties, "
             f"{board['deals']} donnes (ancre : {ANCHOR} = {ANCHOR_RATING:.0f})",
             f"{'':3}{'joueur':<24}{'Elo':>6}  {'IC 95 %':<13}{'parties':>8}{'victoires':>11}{'duels':>8}"]
    for i, r in enumerate(board["ratings"], 1):
        ci = f"[{r['low']:.0f} ; {r['high']:.0f}]" if not math.isnan(r["low"]) else "—"
        lines.append(f"{i:<3}{r['name']:<24}{r['rating']:>6.0f}  {ci:<13}{r['games']:>8}"
                     f"{r['win_rate']:>10.1%}{r['duel_rate']:>8.1%}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Classement Elo d'un pool de joueurs figés")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="inscrire un joueur")
    a.add_argument("name")
    a.add_argument("spec")
    pl = sub.add_parser("play", help="jouer de nouvelles donnes")
    pl.add_argument("--players", nargs="+", help="sous-ensemble du pool (par défaut : tous)")
    pl.add_argument("--modes", nargs="+", default=["reduced", "full"])
    pl.add_argument("--deals", type=int, default=20)
    pl.add_argument("--n-players", type=int, default=4)
    pl.add_argument("--focus", help="seulement les tables où figure ce joueur")
    pl.add_argument("--max-tables", type=int, help="tables tirées au hasard au-delà de ce nombre")
    sub.add_parser("show", help="recalculer et afficher le classement")
    args = p.parse_args()

    if args.cmd == "add":
        add_player(args.name, args.spec)
        print(f"Inscrit : {args.name} = {args.spec}")
        return
    if args.cmd == "play":
        for mode in args.modes:
            play(args.players, mode, args.deals, args.n_players, focus=args.focus, max_tables=args.max_tables)
    report = build_report()
    for board in report["boards"]:
        print(format_board(board))
        print()


if __name__ == "__main__":
    main()
