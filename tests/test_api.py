from pathlib import Path

import chess
from fastapi.testclient import TestClient

from app.main import create_app
from app.vision import encode_jpeg_b64, render_board_image


def test_end_to_end_match_demo_review_stats_puzzles(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test.db", stockfish_path=None, required_stable_frames=1)
    client = TestClient(app)

    # Health & UI
    assert client.get("/").status_code == 200
    health = client.get("/api/health").json()
    assert health["status"] == "ok"

    # Create match
    m = client.post(
        "/api/matches",
        json={
            "title": "Test Living Room Match",
            "white_player": "Alice",
            "black_player": "Bob",
            "orientation": "white",
        },
    ).json()
    match_id = m["id"]

    # Calibrate corners
    cal = client.post(
        f"/api/matches/{match_id}/calibrate",
        json={
            "corners": [[0.15, 0.1], [0.85, 0.1], [0.85, 0.9], [0.15, 0.9]],
            "orientation": "white",
        },
    )
    assert cal.status_code == 200
    assert cal.json()["status"] == "calibrated"

    # Run 4 CV demo steps (1. e4 e5 2. Nf3 Nc6)
    for expected_uci in ["e2e4", "e7e5", "g1f3", "b8c6"]:
        res = client.post(f"/api/matches/{match_id}/demo-step", json={"simulate_hand": False})
        assert res.status_code == 200
        data = res.json()
        assert data["vision"]["status"] == "move_detected"
        assert data["vision"]["move_uci"] == expected_uci

    # Simulate hand occlusion -> must NOT add a move
    hand_res = client.post(f"/api/matches/{match_id}/demo-step", json={"simulate_hand": True}).json()
    assert hand_res["vision"]["status"] in ("occluded", "motion_detected")
    assert hand_res["match"]["move_count"] == 4

    # Manual move + undo + finish
    mv_res = client.post(f"/api/matches/{match_id}/move", json={"move": "Bc4"})
    assert mv_res.status_code == 200
    assert mv_res.json()["move_count"] == 5

    undo_res = client.post(f"/api/matches/{match_id}/undo")
    assert undo_res.status_code == 200
    assert undo_res.json()["move_count"] == 4

    fin_res = client.post(f"/api/matches/{match_id}/finish", json={"result": "1-0"})
    assert fin_res.status_code == 200
    assert fin_res.json()["status"] == "completed"
    assert fin_res.json()["result"] == "1-0"

    # Stats & Puzzles
    stats = client.get("/api/stats").json()
    assert stats["total_matches"] == 1
    assert stats["total_moves"] == 4

    puz_list = client.get("/api/puzzles").json()
    assert len(puz_list["puzzles"]) >= 5
    first_puz_id = puz_list["puzzles"][0]["id"]

    attempt = client.post("/api/puzzles/attempt", json={"puzzle_id": first_puz_id, "solved": True})
    assert attempt.status_code == 200
    assert attempt.json()["stats"]["puzzles_solved"] == 1


def test_websocket_live_camera_stream(tmp_path: Path):
    app = create_app(db_path=tmp_path / "ws.db", stockfish_path=None, required_stable_frames=1)
    client = TestClient(app)
    m = client.post("/api/matches", json={"title": "WS Stream"}).json()
    match_id = m["id"]

    board = chess.Board()
    frame0_b64 = encode_jpeg_b64(render_board_image(board, orientation="white"))

    board.push_uci("d2d4")
    frame1_b64 = encode_jpeg_b64(render_board_image(board, orientation="white"))

    with client.websocket_connect(f"/ws/matches/{match_id}") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "init"

        ws.send_json({"type": "frame", "image": frame0_b64, "include_preview": True})
        msg0 = ws.receive_json()
        assert msg0["type"] == "vision_update"
        assert msg0["vision"]["status"] == "calibrated"

        ws.send_json({"type": "frame", "image": frame1_b64, "include_preview": True})
        msg1 = ws.receive_json()
        assert msg1["type"] == "vision_update"
        assert msg1["vision"]["status"] == "move_detected"
        assert msg1["vision"]["move_uci"] == "d2d4"
        assert msg1["match"]["move_count"] == 1


def test_local_camera_endpoints(tmp_path: Path, monkeypatch):
    board = chess.Board()
    img0 = render_board_image(board, orientation="white")
    board.push_uci("e2e4")
    img1 = render_board_image(board, orientation="white")

    class FakeCapture:
        def __init__(self, _src):
            self._frames = [img0, img0, img1]
            self._idx = 0
            self.released = False

        def isOpened(self):
            return True

        def read(self):
            frame = self._frames[min(self._idx, len(self._frames) - 1)]
            self._idx += 1
            return True, frame

        def release(self):
            self.released = True

    monkeypatch.setattr("app.main.cv2.VideoCapture", FakeCapture)

    app = create_app(db_path=tmp_path / "cam.db", stockfish_path=None, required_stable_frames=1)
    client = TestClient(app)
    match_id = client.post("/api/matches", json={"title": "Local Cam"}).json()["id"]

    start_res = client.post(f"/api/matches/{match_id}/local-camera/start", json={"source": "0"})
    assert start_res.status_code == 200

    t1 = client.post(f"/api/matches/{match_id}/local-camera/tick").json()
    assert t1["vision"]["status"] == "calibrated"

    t2 = client.post(f"/api/matches/{match_id}/local-camera/tick").json()
    assert t2["vision"]["status"] == "move_detected"
    assert t2["vision"]["move_uci"] == "e2e4"
    assert t2["match"]["move_count"] == 1

    stop_res = client.post(f"/api/matches/{match_id}/local-camera/stop")
    assert stop_res.status_code == 200

