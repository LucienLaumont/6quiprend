import random

import pytest
import torch
from fastapi.testclient import TestClient

from engine import DeckMode, Game, GameConfig, Phase
from rl.model import PolicyValueNet, save_model
from server import app as server_app

client = TestClient(server_app.app)


@pytest.fixture
def search_spec(tmp_path, monkeypatch):
    torch.manual_seed(0)
    save_model(PolicyValueNet(hidden=16), tmp_path / "checkpoints" / "m" / "best.pt",
               args={"episode": "game", "reward": "relative", "win_bonus": 1.0})
    monkeypatch.setattr(server_app, "ROOT", tmp_path)
    return "search:checkpoints/m/best.pt?samples=4&top_k=3&horizon=2"


@pytest.mark.parametrize("mode", ["reduced", "full"])
def test_assistant_follows_a_real_game(search_spec, mode):
    """Une vraie partie tourne à côté ; l'assistant ne reçoit que ce que voit le joueur 0."""
    rng = random.Random(1)
    truth = Game(GameConfig(n_players=4, mode=DeckMode(mode)), seed=11)
    sid = client.post("/api/assist", json={"n_players": 4, "mode": mode, "advisor": search_spec}).json()["id"]
    state = client.post(f"/api/assist/{sid}/round", json={"hand": truth.hands[0], "rows": [r[0] for r in truth.rows]}).json()
    assert state["phase"] == "choose_cards" and state["hand"] == truth.hands[0]

    for _ in range(10):
        hint = client.get(f"/api/assist/{sid}/suggest").json()
        assert hint["decision"] == "card" and hint["best"] in truth.hands[0]
        mine = hint["best"]
        choices = {0: mine, **{p: rng.choice(truth.hands[p]) for p in range(1, 4)}}
        truth.submit_cards(choices)
        state = client.post(f"/api/assist/{sid}/turn", json={"my_card": mine, "others": {str(p): c for p, c in choices.items() if p}}).json()
        while truth.phase == Phase.CHOOSE_ROW:
            player, _ = truth.pending_choice
            assert state["pending"]["player"] == player
            if player == 0:
                row = client.get(f"/api/assist/{sid}/suggest").json()["best"]
            else:
                row = rng.randrange(4)  # l'adversaire choisit ; on saisit sa rangée
            truth.choose_row(player, row)
            state = client.post(f"/api/assist/{sid}/row", json={"row": row}).json()
        assert state["rows"] == truth.rows
        assert state["round_penalties"] == truth.round_penalties
        # Cartes vues : le plateau de départ y reste même après un ramassage.
        assert set(state["seen"]) == truth.seen
    assert state["phase"] in ("round_over", "game_over")
    assert state["scores"] == truth.scores

    # Manche suivante : les scores sont repris automatiquement.
    truth.next_round()
    state = client.post(f"/api/assist/{sid}/round", json={"hand": truth.hands[0], "rows": [r[0] for r in truth.rows]}).json()
    assert state["round"] == 2 and state["scores"] == truth.scores


def test_assistant_rejects_bad_input(search_spec):
    sid = client.post("/api/assist", json={"n_players": 3, "advisor": search_spec}).json()["id"]
    hand = list(range(1, 11))
    bad = [
        {"hand": hand, "rows": [11, 12, 13]},  # 3 rangées
        {"hand": hand[:9], "rows": [11, 12, 13, 14]},  # 9 cartes au tour 1
        {"hand": hand, "rows": [10, 12, 13, 14]},  # doublon
        {"hand": hand, "rows": [11, 12, 13, 99]},  # hors paquet réduit (34 cartes à 3 joueurs)
    ]
    for body in bad:
        assert client.post(f"/api/assist/{sid}/round", json=body).status_code == 400
    assert client.post(f"/api/assist/{sid}/round", json={"hand": hand, "rows": [11, 12, 13, 14]}).status_code == 200
    # Carte adverse déjà sur le plateau, joueur manquant, carte absente de ma main
    assert client.post(f"/api/assist/{sid}/turn", json={"my_card": 1, "others": {"1": 11, "2": 20}}).status_code == 400
    assert client.post(f"/api/assist/{sid}/turn", json={"my_card": 1, "others": {"1": 20}}).status_code == 400
    assert client.post(f"/api/assist/{sid}/turn", json={"my_card": 30, "others": {"1": 20, "2": 21}}).status_code == 400
    assert client.post(f"/api/assist/{sid}/row", json={"row": 0}).status_code == 409


def test_assistant_mid_round_join(search_spec):
    sid = client.post("/api/assist", json={"n_players": 4, "advisor": search_spec}).json()["id"]
    body = {"hand": [3, 9, 15, 22, 30, 37, 41, 44], "rows": [5, 18, 27, 40], "played": [1, 2, 6, 7, 8, 10, 11, 12], "turn": 2}
    state = client.post(f"/api/assist/{sid}/round", json=body).json()
    assert state["turn"] == 2 and state["unseen"] == 44 - 8 - 4 - 8
    assert client.get(f"/api/assist/{sid}/suggest").json()["best"] in body["hand"]


def test_assistant_stats_follow_the_rounds(search_spec):
    """Bilan : têtes, rangées ramassées et conseils suivis concordent avec la partie réelle."""
    rng = random.Random(3)
    truth = Game(GameConfig(n_players=3), seed=5)
    sid = client.post("/api/assist", json={"n_players": 3, "advisor": search_spec}).json()["id"]
    assert client.get(f"/api/assist/{sid}/stats").json()["rounds"] == []
    taken = [[0] * 3, [0] * 3]
    followed = []
    for rnd in range(2):
        followed.append(0)
        client.post(f"/api/assist/{sid}/round", json={"hand": truth.hands[0], "rows": [r[0] for r in truth.rows]})
        for t in range(10):
            hand = truth.hands[0]
            advised = hand[0]
            mine = advised if t % 2 == 0 else hand[-1]
            followed[rnd] += mine == advised
            choices = {0: mine, **{p: rng.choice(truth.hands[p]) for p in (1, 2)}}
            before = len(truth.events)
            truth.submit_cards(choices)
            body = {"my_card": mine, "others": {"1": choices[1], "2": choices[2]}, "advised": advised, "gap": None if mine == advised else -0.5}
            client.post(f"/api/assist/{sid}/turn", json=body)
            while truth.phase == Phase.CHOOSE_ROW:
                player, _ = truth.pending_choice
                row = rng.randrange(4)
                truth.choose_row(player, row)
                client.post(f"/api/assist/{sid}/row", json={"row": row})
            for e in truth.events[before:]:
                if type(e).__name__ == "RowTaken":
                    taken[rnd][e.player] += 1
        st = client.get(f"/api/assist/{sid}/stats").json()
        r = st["rounds"][rnd]
        assert r["done"] and r["round"] == rnd + 1
        assert [p["heads"] for p in r["players"]] == truth.round_penalties
        assert [p["takes"] for p in r["players"]] == taken[rnd]
        assert all(sum(p["per_turn"]) == p["heads"] and len(p["cards"]) == 10 for p in r["players"])
        assert r["advice"]["total"] == 10 and r["advice"]["followed"] == followed[rnd]
        assert r["advice"]["gap"] == -0.5 * (10 - followed[rnd])
        if truth.phase == Phase.GAME_OVER:
            break
        truth.next_round()
    g = st["game"]
    assert len(st["rounds"]) == len(g["timeline"]) - 1
    assert [p["score"] for p in g["players"]] == truth.scores
    assert g["timeline"][-1] == truth.scores
    assert [p["takes"] for p in g["players"]] == [sum(x) for x in zip(*taken[: len(st["rounds"])])]
    assert g["advice"]["followed"] == sum(followed)


def test_assistant_redeal_replaces_the_round(search_spec):
    sid = client.post("/api/assist", json={"n_players": 3, "advisor": search_spec}).json()["id"]
    deal = {"hand": list(range(1, 11)), "rows": [11, 12, 13, 14]}
    client.post(f"/api/assist/{sid}/round", json=deal)
    client.post(f"/api/assist/{sid}/turn", json={"my_card": 1, "others": {"1": 20, "2": 21}})
    client.post(f"/api/assist/{sid}/round", json=deal)  # on corrige la donne
    rounds = client.get(f"/api/assist/{sid}/stats").json()["rounds"]
    assert len(rounds) == 1 and rounds[0]["turns"] == [] and not rounds[0]["done"]
