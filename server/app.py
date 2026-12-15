"""Serveur web : jouer contre les IA et obtenir des conseils.

Lancement :
    python -m server            (puis ouvrir http://127.0.0.1:8000)
"""

from __future__ import annotations

import csv
import json
import re
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents import AGENT_NAMES, Agent, CountingAgent, make_agent
from engine import CardPlaced, CardsRevealed, DeckMode, Game, GameConfig, Phase, RoundEnded, RowTaken
from engine.cards import MAX_PLAYERS, MIN_PLAYERS

from .assist_stats import game_stats, round_record, round_stats

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
HUMAN = 0

app = FastAPI(title="Rangées — IA")


@app.middleware("http")
async def revalidate_pages(request, call_next):
    """Pages et fichiers de web/ : le navigateur revérifie à chaque chargement (réponse 304 si rien n'a changé),
    pour qu'une modification de l'interface se voie sans vider le cache."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


_lock = threading.Lock()
_sessions: dict[str, "Session"] = {}
_agent_cache: dict[str, Agent] = {}


SEARCH_PARAMS = "samples=32&top_k=5&horizon=3"


def available_agents() -> list[str]:
    recent = lambda p: p.stat().st_mtime  # noqa: E731
    models = sorted(ROOT.glob("checkpoints/*/best.pt"), key=recent, reverse=True)
    per_mode = sorted(ROOT.glob("checkpoints/*/best-*.pt"), key=recent, reverse=True)  # un modèle par mode
    paths = [p.relative_to(ROOT).as_posix() for p in models + per_mode]
    return [f"search:{p}?{SEARCH_PARAMS}" for p in paths] + [f"rl:{p}" for p in paths] + list(AGENT_NAMES)


def get_agent(spec: str) -> Agent:
    """Les joueurs sont sans état : une instance par type suffit."""
    if spec not in _agent_cache:
        if spec.startswith(("rl:", "search:")):
            kind, _, rest = spec.partition(":")
            rel, sep, query = rest.partition("?")
            spec_path = ROOT / rel
            if not spec_path.is_file():
                raise HTTPException(400, f"Modèle introuvable : {rel}")
            _agent_cache[spec] = make_agent(f"{kind}:{spec_path}{sep}{query}")
        else:
            try:
                _agent_cache[spec] = make_agent(spec, seed=0)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
    return _agent_cache[spec]


class Session:
    def __init__(self, config: GameConfig, bots: list[str], advisor: str) -> None:
        self.game = Game(config)
        self.bots = ["", *bots]  # bots[p] tient le siège p ; le siège 0 est le joueur humain
        self.advisor = advisor
        self.cursor = 0  # index du premier événement pas encore envoyé au navigateur
        # Bilan : manches closes, et pour la manche en cours son premier événement, les scores de départ
        # et le conseil donné à chaque tour (s'il a été demandé).
        self.archive: list[dict] = []
        self.round_start = 0
        self.scores_before = [0] * config.n_players
        self.history: list[dict] = []
        self.hint: dict | None = None  # dernier conseil de carte : on le compare à la carte jouée

    def opponents(self) -> list[Agent | None]:
        return [None] + [get_agent(b) for b in self.bots[1:]]

    def resolve_ai_row_choices(self) -> None:
        game = self.game
        while game.phase == Phase.CHOOSE_ROW and game.pending_choice[0] != HUMAN:  # type: ignore[index]
            player = game.pending_choice[0]  # type: ignore[index]
            game.choose_row(player, get_agent(self.bots[player]).choose_row(game.view(player)))

    def note_advice(self, card: int) -> None:
        """Garde le conseil du tour (et l'écart estimé si la carte jouée en diffère) pour le bilan."""
        g, h = self.game, self.hint
        if not h or h["round"] != g.round_index or h["turn"] != g.turn:
            return
        values, best = h["values"], str(h["best"])
        gap = None
        if card != h["best"] and str(card) in values and best in values:
            if h["kind"] == "search":  # têtes estimées : plus haut = mieux
                gap = round(values[str(card)] - values[best], 2)
            elif h["kind"] == "expected_penalty":  # coût espéré : plus bas = mieux
                gap = round(values[best] - values[str(card)], 2)
        self.history.append({"turn": g.turn + 1, "advised": h["best"], "gap": gap})

    def keep_hint(self, hint: dict) -> dict:
        if hint["decision"] == "card":
            self.hint = {**hint, "round": self.game.round_index, "turn": self.game.turn}
        return hint

    def record(self) -> dict:
        g = self.game
        current = SimpleNamespace(events=g.events[self.round_start :], round_index=g.round_index, round_penalties=g.round_penalties)
        done = g.phase in (Phase.ROUND_OVER, Phase.GAME_OVER)
        return round_record(current, self.history, self.scores_before, 0, done)

    def next_round(self) -> None:
        self.archive.append(self.record())
        self.game.next_round()
        self.round_start = len(self.game.events)
        self.scores_before = list(self.game.scores)
        self.history = []


def _event_json(event) -> dict:
    kinds = {CardsRevealed: "revealed", CardPlaced: "placed", RowTaken: "taken", RoundEnded: "round_ended"}
    data = asdict(event)
    if isinstance(event, CardsRevealed):
        data["cards"] = {str(p): c for p, c in event.cards.items()}
    return {"type": kinds[type(event)], **data}


def state_json(sid: str, session: Session) -> dict:
    game = session.game
    view = game.view(HUMAN)
    events = [_event_json(e) for e in game.events[session.cursor :]]
    session.cursor = len(game.events)
    pending = game.pending_choice
    return {
        "id": sid,
        "phase": game.phase.value,
        "n_players": game.n_players,
        "mode": game.config.mode.value,
        "target_score": game.config.target_score,
        "round": game.round_index + 1,
        "turn": game.turn,
        "rows": [list(r) for r in game.rows],
        "hand": list(view.hand),
        "scores": list(game.scores),
        "round_penalties": list(game.round_penalties),
        "pending": {"player": pending[0], "card": pending[1]} if pending else None,
        "players": ["Toi"] + [f"IA {p}" for p in range(1, game.n_players)],
        "bots": session.bots,
        "opponent": session.bots[1] if len(session.bots) > 1 else "",
        "advisor": session.advisor,
        "winners": game.winners() if game.phase == Phase.GAME_OVER else [],
        "events": events,
    }


def _session(sid: str) -> Session:
    if sid not in _sessions:
        raise HTTPException(404, "Partie introuvable")
    return _sessions[sid]


# --- API ------------------------------------------------------------------------


class NewGame(BaseModel):
    n_players: int = Field(4, ge=MIN_PLAYERS, le=MAX_PLAYERS)
    mode: DeckMode = DeckMode.REDUCED
    target_score: int = Field(66, ge=1)
    opponent: str = "counting"
    opponents: list[str] | None = None  # un bot par siège (sièges 1 à n-1) ; sinon `opponent` partout
    advisor: str = "counting"


class PlayCard(BaseModel):
    card: int


class ChooseRow(BaseModel):
    row: int = Field(ge=0, le=3)


@app.get("/api/agents")
def list_agents() -> dict:
    return {"agents": available_agents()}


@app.post("/api/games")
def new_game(req: NewGame) -> dict:
    bots = req.opponents if req.opponents is not None else [req.opponent] * (req.n_players - 1)
    if len(bots) != req.n_players - 1:
        raise HTTPException(400, f"Il faut un bot par siège adverse ({req.n_players - 1})")
    for spec in {*bots, req.advisor}:
        get_agent(spec)
    sid = uuid.uuid4().hex[:12]
    config = GameConfig(n_players=req.n_players, mode=req.mode, target_score=req.target_score)
    with _lock:
        _sessions[sid] = Session(config, bots, req.advisor)
        return state_json(sid, _sessions[sid])


@app.get("/api/games/{sid}")
def get_game(sid: str) -> dict:
    with _lock:
        return state_json(sid, _session(sid))


@app.post("/api/games/{sid}/play")
def play(sid: str, req: PlayCard) -> dict:
    with _lock:
        s = _session(sid)
        game = s.game
        if game.phase != Phase.CHOOSE_CARDS:
            raise HTTPException(409, "Ce n'est pas le moment de jouer une carte")
        if req.card not in game.hands[HUMAN]:
            raise HTTPException(400, f"Tu n'as pas la carte {req.card}")
        s.note_advice(req.card)
        ai = s.opponents()
        choices = {HUMAN: req.card}
        for p in range(1, game.n_players):
            choices[p] = ai[p].choose_card(game.view(p))
        game.submit_cards(choices)
        s.resolve_ai_row_choices()
        return state_json(sid, s)


@app.post("/api/games/{sid}/row")
def choose_row(sid: str, req: ChooseRow) -> dict:
    with _lock:
        s = _session(sid)
        if s.game.pending_choice is None or s.game.pending_choice[0] != HUMAN:
            raise HTTPException(409, "Aucun choix de rangée attendu")
        s.game.choose_row(HUMAN, req.row)
        s.resolve_ai_row_choices()
        return state_json(sid, s)


@app.post("/api/games/{sid}/next-round")
def next_round(sid: str) -> dict:
    with _lock:
        s = _session(sid)
        if s.game.phase != Phase.ROUND_OVER:
            raise HTTPException(409, "La manche n'est pas terminée")
        s.next_round()
        return state_json(sid, s)


@app.get("/api/games/{sid}/hint")
def hint(sid: str) -> dict:
    """Conseil pour le joueur humain : probabilités (IA entraînée) ou coût espéré (counting)."""
    with _lock:
        s = _session(sid)
        view = s.game.view(HUMAN)
        if view.phase not in (Phase.CHOOSE_CARDS, Phase.CHOOSE_ROW) or (
            view.phase == Phase.CHOOSE_ROW and view.pending_card is None
        ):
            raise HTTPException(409, "Pas de décision à prendre")
        advisor = get_agent(s.advisor)
        is_row = view.pending_card is not None
        if hasattr(advisor, "analyze") and not is_row:
            analysis = advisor.analyze(view)  # type: ignore[attr-defined]
            return s.keep_hint({
                "decision": "card",
                "kind": "search",
                "advisor": s.advisor,
                "best": advisor.pick(analysis),  # type: ignore[attr-defined]
                "values": {str(a.card): round(a.heads, 2) for a in analysis},
            })
        if hasattr(advisor, "action_probs"):
            values = advisor.action_probs(view)  # type: ignore[attr-defined]
            best = max(values, key=values.get)
            kind = "probability"
        elif isinstance(advisor, CountingAgent) and not is_row:
            values = advisor.card_costs(view)
            best = advisor.choose_card(view)
            kind = "expected_penalty"
        else:
            best = advisor.choose_row(view) if is_row else advisor.choose_card(view)
            values = {best: 1.0}
            kind = "choice"
        return s.keep_hint({
            "decision": "row" if is_row else "card",
            "kind": kind,
            "advisor": s.advisor,
            "best": best,
            "values": {str(k): round(float(v), 4) for k, v in values.items()},
        })


@app.get("/api/games/{sid}/stats")
def game_stats_route(sid: str) -> dict:
    """Bilan joueur par joueur, au même format que celui de l'assistant."""
    with _lock:
        s = _session(sid)
        g = s.game
        n = g.n_players
        records = s.archive + [s.record()]
        return {
            "n_players": n,
            "target_score": g.config.target_score,
            "phase": g.phase.value,
            "rounds": [round_stats(r, n) for r in records],
            "game": game_stats(records, n, g.total_penalties()),
        }


# --- Suivi de l'entraînement ------------------------------------------------------

RUNS = ROOT / "checkpoints"
STALE_SECONDS = 120  # un entraînement « en cours » qui n'écrit plus rien depuis 2 min est considéré arrêté


def _run_dir(name: str) -> Path:
    if not re.fullmatch(r"[\w.-]+", name) or not (RUNS / name).is_dir():
        raise HTTPException(404, "Entraînement introuvable")
    return RUNS / name


def _read_run_info(run: Path) -> dict:
    info: dict = {}
    if (run / "run.json").is_file():
        try:
            info = json.loads((run / "run.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            info = {}
    metrics = run / "metrics.jsonl"
    legacy = run / "log.csv"
    source = metrics if metrics.is_file() else legacy if legacy.is_file() else None
    updated = source.stat().st_mtime if source else run.stat().st_mtime
    status = info.get("status", "done")
    if status == "running" and time.time() - updated > STALE_SECONDS:
        status = "stale"
    return {
        "name": run.name,
        "status": status,
        "updated": updated,
        "started": info.get("started"),
        "device": info.get("device"),
        "args": info.get("args", {}),
        "best_gap": info.get("best_gap"),
        "best": info.get("best"),
        "objective": info.get("objective"),
        "ended": info.get("ended"),
        "note": info.get("note"),
        "has_model": (run / "best.pt").is_file(),
    }


def _read_metrics(run: Path) -> list[dict]:
    metrics = run / "metrics.jsonl"
    if metrics.is_file():
        rows = []
        for line in metrics.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # ligne en cours d'écriture
        return rows
    legacy = run / "log.csv"
    if legacy.is_file():  # anciens entraînements (avant metrics.jsonl)
        with legacy.open(newline="", encoding="utf-8") as f:
            return [{k: float(v) for k, v in r.items() if v not in ("", None)} for r in csv.DictReader(f)]
    return []


@app.get("/api/runs")
def list_runs() -> dict:
    if not RUNS.is_dir():
        return {"runs": []}
    runs = [_read_run_info(d) for d in RUNS.iterdir() if d.is_dir()]
    runs.sort(key=lambda r: r["updated"], reverse=True)
    return {"runs": runs}


@app.get("/api/runs/{name}/metrics")
def run_metrics(name: str, since: int = 0) -> dict:
    run = _run_dir(name)
    rows = _read_metrics(run)
    return {"info": _read_run_info(run), "rows": rows[since:], "next": len(rows)}


# --- Rapports d'évaluation (python -m evaluation) ----------------------------------

REPORTS = ROOT / "reports"


@app.get("/api/reports")
def list_reports() -> dict:
    if not REPORTS.is_dir():
        return {"reports": []}
    out = []
    for path in sorted(REPORTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        out.append({
            "name": path.stem,
            "candidate": data.get("candidate"),
            "baseline": data.get("baseline"),
            "created": data.get("created"),
            "configs": len(data.get("results", [])),
        })
    return {"reports": out}


@app.get("/api/reports/{name}")
def get_report(name: str) -> dict:
    path = REPORTS / f"{name}.json"
    if not re.fullmatch(r"[\w.-]+", name) or not path.is_file():
        raise HTTPException(404, "Rapport introuvable")
    return json.loads(path.read_text(encoding="utf-8"))


# --- Pages ----------------------------------------------------------------------


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "home.html")


@app.get("/jouer")
def play_page() -> FileResponse:
    return FileResponse(WEB / "jouer.html")


@app.get("/training")
def training() -> FileResponse:
    return FileResponse(WEB / "training.html")


@app.get("/evaluation")
def evaluation_page() -> FileResponse:
    return FileResponse(WEB / "evaluation.html")


@app.get("/assistant")
def assistant_page() -> FileResponse:
    return FileResponse(WEB / "assistant.html")


from .assistant import router as assistant_router  # noqa: E402

app.include_router(assistant_router)


app.mount("/static", StaticFiles(directory=WEB), name="static")
