import json

from fastapi.testclient import TestClient

from server import app as server_app

client = TestClient(server_app.app)


def test_full_game_against_ai():
    state = client.post("/api/games", json={"n_players": 3, "opponent": "counting", "advisor": "counting"}).json()
    sid = state["id"]
    assert len(state["hand"]) == 10 and len(state["rows"]) == 4
    for _ in range(200):
        phase = state["phase"]
        if phase == "game_over":
            break
        if phase == "round_over":
            state = client.post(f"/api/games/{sid}/next-round").json()
        elif phase == "choose_row":
            assert state["pending"]["player"] == 0
            hint = client.get(f"/api/games/{sid}/hint").json()
            assert hint["decision"] == "row"
            state = client.post(f"/api/games/{sid}/row", json={"row": hint["best"]}).json()
        else:
            hint = client.get(f"/api/games/{sid}/hint").json()
            assert hint["decision"] == "card" and hint["best"] in state["hand"]
            assert set(map(int, hint["values"])) == set(state["hand"])
            state = client.post(f"/api/games/{sid}/play", json={"card": hint["best"]}).json()
            assert any(e["type"] == "revealed" for e in state["events"])
    assert state["phase"] == "game_over" and state["winners"]


def test_hint_with_trained_model(tmp_path, monkeypatch):
    import torch

    from rl.model import PolicyValueNet, save_model

    torch.manual_seed(0)
    save_model(PolicyValueNet(hidden=16), tmp_path / "checkpoints" / "m" / "best.pt")
    monkeypatch.setattr(server_app, "ROOT", tmp_path)
    spec = "rl:checkpoints/m/best.pt"
    state = client.post("/api/games", json={"opponent": spec, "advisor": spec}).json()
    hint = client.get(f"/api/games/{state['id']}/hint").json()
    assert hint["kind"] == "probability" and hint["best"] in state["hand"]
    state = client.post(f"/api/games/{state['id']}/play", json={"card": hint["best"]}).json()
    assert len(state["hand"]) == 9


def test_invalid_actions():
    sid = client.post("/api/games", json={"n_players": 2}).json()["id"]
    assert client.post(f"/api/games/{sid}/play", json={"card": 999}).status_code == 400
    assert client.post(f"/api/games/{sid}/row", json={"row": 0}).status_code == 409
    assert client.post(f"/api/games/{sid}/next-round").status_code == 409
    assert client.get("/api/games/inconnu").status_code == 404
    assert client.post("/api/games", json={"opponent": "nope"}).status_code == 400


def test_runs_api(tmp_path, monkeypatch):
    run = tmp_path / "essai"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"status": "done", "args": {"iterations": 2}}))
    rows = [{"iteration": 1, "train_penalty": 12.0}, {"iteration": 2, "train_penalty": 11.0}]
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr(server_app, "RUNS", tmp_path)

    runs = client.get("/api/runs").json()["runs"]
    assert [r["name"] for r in runs] == ["essai"] and runs[0]["status"] == "done"
    data = client.get("/api/runs/essai/metrics?since=1").json()
    assert data["next"] == 2 and data["rows"] == rows[1:]
    assert client.get("/api/runs/..%2F..%2Fetc/metrics").status_code == 404
