"""Mode assistant : suivre une vraie partie et conseiller le joueur.

Le joueur saisit sa main et le plateau en début de manche, puis à chaque tour les cartes
révélées par les adversaires. Le moteur pose les cartes et compte les têtes ; il demande
seulement quelle rangée un adversaire a ramassée quand sa carte était trop basse.
Les mains adverses restent inconnues : le conseiller ne s'appuie que sur l'information visible.
"""

from __future__ import annotations

import threading
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from engine import N_ROWS, DeckMode, Game, GameConfig, Phase, RowTaken
from engine.cards import HAND_SIZE, MAX_PLAYERS, MIN_PLAYERS, deck_cards

from .assist_stats import game_stats, round_record, round_stats

router = APIRouter(prefix="/api/assist")
_lock = threading.Lock()
_sessions: dict[str, "AssistSession"] = {}
ME = 0


class AssistSession:
    def __init__(self, config: GameConfig, advisor: str) -> None:
        self.config = config
        self.advisor = advisor
        self.game: Game | None = None
        self.history: list[dict] = []  # tours joués (pour l'affichage)
        self.archive: list[dict] = []  # manches terminées (pour les statistiques)
        self.scores_before: list[int] = []
        self.first_turn = 0

    def record(self) -> dict | None:
        """Manche en cours (ou qui vient de finir), telle que l'ont vue les saisies."""
        g = self.game
        if g is None:
            return None
        return round_record(g, self.history, self.scores_before, self.first_turn, g.phase in (Phase.ROUND_OVER, Phase.GAME_OVER))

    def records(self) -> list[dict]:
        cur = self.record()
        return self.archive + ([cur] if cur else [])

    def start_round(self, hand: list[int], rows: list[int], played: list[int], scores: list[int], round_index: int, turn: int) -> None:
        n = self.config.n_players
        g = self.game
        if g is not None and round_index > g.round_index:
            self.archive.append(self.record())  # la manche précédente est close ; une redonne la remplace
        self.scores_before = list(scores)
        self.first_turn = turn
        hands = [sorted(hand)] + [[] for _ in range(n - 1)]
        self.game = Game.from_state(
            self.config,
            hands,
            [[c] for c in rows],
            set(rows) | set(played),
            scores,
            [0] * n,
            turn,
            round_index,
        )
        self.history = []


def _validate_round(config: GameConfig, hand: list[int], rows: list[int], played: list[int], turn: int) -> None:
    deck = set(deck_cards(config.mode, config.n_players))
    cards = hand + rows + played
    if len(rows) != N_ROWS:
        raise HTTPException(400, f"Il faut exactement {N_ROWS} cartes sur le plateau")
    if len(hand) != HAND_SIZE - turn:
        raise HTTPException(400, f"Il faut {HAND_SIZE - turn} cartes en main au tour {turn + 1}")
    if len(set(cards)) != len(cards):
        raise HTTPException(400, "Une même carte est saisie deux fois")
    outside = sorted(set(cards) - deck)
    if outside:
        raise HTTPException(400, f"Cartes hors du paquet de ce mode : {outside}")


def _state(sid: str, s: AssistSession) -> dict:
    g = s.game
    pending = g.pending_choice if g else None
    return {
        "id": sid,
        "n_players": s.config.n_players,
        "mode": s.config.mode.value,
        "target_score": s.config.target_score,
        "advisor": s.advisor,
        "phase": g.phase.value if g else "setup",
        "round": (g.round_index + 1) if g else 0,
        "turn": g.turn if g else 0,
        "hand": list(g.hands[ME]) if g else [],
        "rows": [list(r) for r in g.rows] if g else [],
        "scores": list(g.scores) if g else [],
        "round_penalties": list(g.round_penalties) if g else [],
        "pending": {"player": pending[0], "card": pending[1]} if pending else None,
        "unseen": len(g.view(ME).unseen) if g else 0,
        # Cartes révélées cette manche (plateau de départ compris, même ramassé) : la page s'y fie pour ne plus les proposer.
        "seen": sorted(g.seen) if g else [],
        "history": s.history,
        "taken": [
            {"player": e.player, "row": e.row, "card": e.card, "penalty": e.penalty, "reason": e.reason}
            for e in (g.events if g else [])
            if isinstance(e, RowTaken)
        ],
    }


def _session(sid: str) -> AssistSession:
    if sid not in _sessions:
        raise HTTPException(404, "Session introuvable")
    return _sessions[sid]


class NewSession(BaseModel):
    n_players: int = Field(4, ge=MIN_PLAYERS, le=MAX_PLAYERS)
    mode: DeckMode = DeckMode.REDUCED
    target_score: int = Field(66, ge=1)
    advisor: str


class RoundSetup(BaseModel):
    hand: list[int]
    rows: list[int]
    played: list[int] = []  # cartes déjà vues cette manche (si on rejoint en cours de manche)
    turn: int = Field(0, ge=0, lt=HAND_SIZE)
    scores: list[int] | None = None  # scores avant la manche (par défaut : scores suivis)


class TurnInput(BaseModel):
    my_card: int
    others: dict[int, int]  # joueur (1..n-1) -> carte révélée
    advised: int | None = None  # carte conseillée à ce tour (pour le bilan)
    gap: float | None = None  # écart estimé (têtes) entre ma carte et le conseil, si simulé


class RowInput(BaseModel):
    row: int = Field(ge=0, le=3)


@router.post("")
def new_session(req: NewSession) -> dict:
    from .app import get_agent

    get_agent(req.advisor)
    sid = uuid.uuid4().hex[:12]
    with _lock:
        _sessions[sid] = AssistSession(GameConfig(req.n_players, req.mode, req.target_score), req.advisor)
        return _state(sid, _sessions[sid])


@router.post("/{sid}/round")
def new_round(sid: str, req: RoundSetup) -> dict:
    with _lock:
        s = _session(sid)
        _validate_round(s.config, req.hand, req.rows, req.played, req.turn)
        n = s.config.n_players
        g = s.game
        if req.scores is not None:
            if len(req.scores) != n:
                raise HTTPException(400, f"Il faut {n} scores")
            scores = req.scores
        else:
            scores = list(g.scores) if g else [0] * n
        round_index = (g.round_index + 1) if g and g.phase in (Phase.ROUND_OVER, Phase.GAME_OVER) else (g.round_index if g else 0)
        s.start_round(req.hand, req.rows, req.played, scores, round_index, req.turn)
        return _state(sid, s)


@router.get("/{sid}")
def get_session(sid: str) -> dict:
    with _lock:
        s = _session(sid)
        return _state(sid, s)


@router.get("/{sid}/suggest")
def suggest(sid: str) -> dict:
    """Analyse du conseiller pour la décision en cours (carte à jouer ou rangée à ramasser)."""
    from .app import get_agent

    with _lock:
        s = _session(sid)
        g = s.game
        if g is None:
            raise HTTPException(409, "Saisis d'abord ta main et le plateau")
        view = g.view(ME)
        advisor = get_agent(s.advisor)
        if g.phase == Phase.CHOOSE_ROW and g.pending_choice[0] == ME:  # type: ignore[index]
            row = advisor.choose_row(view)
            return {"decision": "row", "best": row, "rows": [sum(_heads(c) for c in r) for r in g.rows]}
        if g.phase != Phase.CHOOSE_CARDS:
            raise HTTPException(409, "Pas de décision à prendre")
        if hasattr(advisor, "analyze"):
            analysis = advisor.analyze(view)
            return {
                "decision": "card",
                "kind": "search",
                "best": advisor.pick(analysis),
                "cards": [
                    {"card": a.card, "prior": round(a.prior, 4), "heads": round(a.heads, 2), "std_err": round(a.std_err / advisor.reward_scale, 2), "gain": round(a.gain / advisor.reward_scale, 2), "gain_err": round(a.gain_err / advisor.reward_scale, 2)}
                    for a in analysis
                ],
                "objective": advisor.reward,
            }
        if hasattr(advisor, "action_probs"):
            probs = advisor.action_probs(view)
            best = max(probs, key=probs.get)
            return {"decision": "card", "kind": "policy", "best": best, "cards": [{"card": c, "prior": round(p, 4)} for c, p in sorted(probs.items(), key=lambda x: -x[1])]}
        return {"decision": "card", "kind": "choice", "best": advisor.choose_card(view), "cards": []}


def _heads(card: int) -> int:
    from engine import BULLHEADS

    return BULLHEADS[card]


@router.post("/{sid}/turn")
def play_turn(sid: str, req: TurnInput) -> dict:
    with _lock:
        s = _session(sid)
        g = s.game
        if g is None or g.phase != Phase.CHOOSE_CARDS:
            raise HTTPException(409, "Ce n'est pas le moment de saisir un tour")
        n = s.config.n_players
        if set(req.others) != set(range(1, n)):
            raise HTTPException(400, f"Il faut la carte de chacun des {n - 1} adversaires")
        if req.my_card not in g.hands[ME]:
            raise HTTPException(400, f"Tu n'as pas la carte {req.my_card}")
        visible = set(g.seen) | set(g.hands[ME])
        cards = list(req.others.values())
        if len(set(cards)) != len(cards) or any(c in visible for c in cards):
            raise HTTPException(400, "Une carte adverse est déjà connue (en main, sur le plateau ou déjà jouée)")
        deck = g.deck
        if any(c not in deck for c in cards):
            raise HTTPException(400, "Carte adverse hors du paquet de ce mode")
        for p, c in req.others.items():
            g.hands[p] = [c]  # on ne connaît que la carte révélée
        s.history.append({
            "turn": g.turn + 1,
            "cards": {"0": req.my_card, **{str(p): c for p, c in req.others.items()}},
            "advised": req.advised,
            "gap": req.gap,
        })
        g.submit_cards({ME: req.my_card, **req.others})
        return _state(sid, s)


@router.post("/{sid}/row")
def choose_row(sid: str, req: RowInput) -> dict:
    """Rangée ramassée par le joueur dont la carte est trop basse (toi ou un adversaire)."""
    with _lock:
        s = _session(sid)
        g = s.game
        if g is None or g.phase != Phase.CHOOSE_ROW:
            raise HTTPException(409, "Aucun choix de rangée en attente")
        g.choose_row(g.pending_choice[0], req.row)  # type: ignore[index]
        return _state(sid, s)


@router.get("/{sid}/stats")
def stats(sid: str) -> dict:
    """Bilan joueur par joueur : la manche en cours (ou la dernière) et la partie entière."""
    with _lock:
        s = _session(sid)
        n = s.config.n_players
        records = s.records()
        g = s.game
        return {
            "n_players": n,
            "target_score": s.config.target_score,
            "phase": g.phase.value if g else "setup",
            "rounds": [round_stats(r, n) for r in records],
            "game": game_stats(records, n, g.total_penalties() if g else [0] * n),
        }

