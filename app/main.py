"""FastAPI application serving REST endpoints, WebSocket live streaming, and the web UI."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import chess
import cv2
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.analyzer import (
    ChessAnalyzer,
    build_pgn,
    compute_player_accuracies,
    detect_opening,
)
from app.models import (
    CalibrationCorners,
    CreateMatchRequest,
    FinishMatchRequest,
    ManualMoveRequest,
    MatchDetail,
    MatchStore,
    MatchSummary,
    PlayerStats,
    PuzzleAttemptRequest,
)
from app.puzzles import PUZZLE_BANK, get_all_themes, recommend_puzzles
from app.vision import (
    BoardVisionTracker,
    VisionResult,
    decode_base64_image,
    encode_jpeg_b64,
    render_board_image,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Classic demo game (Italian Game / Fried Liver style tactical sequence) for live CV simulation
DEMO_GAME_UCI = [
    "e2e4", "e7e5",
    "g1f3", "b8c6",
    "f1c4", "f8c5",
    "c2c3", "g8f6",
    "d2d4", "e5d4",
    "c3d4", "c5b4",
    "b1c3", "f6e4",
    "e1g1", "e4c3",
    "b2c3", "b4c3",
    "d1b3", "c3a1",
    "c4f7", "e8f8",
    "c1g5", "c6e7",
]


class FrameRequest(BaseModel):
    frame_b64: str
    include_preview: bool = False


class DemoStepRequest(BaseModel):
    simulate_hand: bool = False


class LocalCameraStartRequest(BaseModel):
    source: str = "0"


def _board_from_match(match: MatchDetail) -> chess.Board:
    board = chess.Board()
    for m in match.moves:
        board.push_uci(m.uci)
    return board


def create_app(
    db_path: Path | str | None = None,
    stockfish_path: str | None = None,
    required_stable_frames: int = 2,
) -> FastAPI:
    app = FastAPI(title="ChessVision Live", version="0.1.0")
    store = MatchStore(db_path=db_path)
    analyzer = ChessAnalyzer(stockfish_path=stockfish_path)
    trackers: dict[str, BoardVisionTracker] = {}
    match_locks: dict[str, asyncio.Lock] = {}
    local_cameras: dict[str, Any] = {}

    def get_lock(match_id: str) -> asyncio.Lock:
        if match_id not in match_locks:
            match_locks[match_id] = asyncio.Lock()
        return match_locks[match_id]

    def get_tracker(match: MatchDetail) -> BoardVisionTracker:
        if match.id not in trackers:
            trackers[match.id] = BoardVisionTracker(
                orientation=match.orientation,
                required_stable_frames=required_stable_frames,
            )
        return trackers[match.id]

    def _apply_and_save_move(
        match: MatchDetail,
        board: chess.Board,
        move: chess.Move,
        confidence: float = 1.0,
    ) -> MatchDetail:
        ply = len(match.moves) + 1
        record = analyzer.analyze_move(board, move, ply=ply, confidence=confidence)
        match.moves.append(record)
        board.push(move)

        match.current_fen = board.fen()
        match.move_count = len(match.moves)
        eco, opening_name = detect_opening([m.uci for m in match.moves])
        match.opening_eco = eco
        match.opening_name = opening_name
        w_acc, b_acc = compute_player_accuracies(match.moves)
        match.white_accuracy = w_acc
        match.black_accuracy = b_acc

        if board.is_game_over():
            match.status = "completed"
            match.result = board.result()

        match.pgn = build_pgn(
            match.moves,
            white_player=match.white_player,
            black_player=match.black_player,
            result=match.result,
            opening_name=match.opening_name,
            opening_eco=match.opening_eco,
        )
        match.updated_at = time.time()
        store.save_match(match)
        return match

    def _process_frame_sync(
        match_id: str,
        frame_b64: str,
        include_preview: bool,
    ) -> dict[str, Any]:
        match = store.get_match(match_id)
        if not match:
            raise KeyError("Match not found")

        img = decode_base64_image(frame_b64)
        if img is None:
            raise ValueError("Invalid image data")

        tracker = get_tracker(match)
        board = _board_from_match(match)
        vision: VisionResult = tracker.process_frame(
            img,
            board,
            include_preview=include_preview,
            auto_commit_reference=True,
        )

        if vision.status == "move_detected" and vision.move_uci:
            move = chess.Move.from_uci(vision.move_uci)
            if move in board.legal_moves:
                match = _apply_and_save_move(match, board, move, confidence=vision.confidence)

        return {
            "vision": {
                "status": vision.status,
                "message": vision.message,
                "move_uci": vision.move_uci,
                "move_san": vision.move_san,
                "confidence": vision.confidence,
                "changed_squares": vision.changed_squares,
                "warped_jpeg_b64": vision.warped_jpeg_b64,
            },
            "match": match.model_dump(),
        }

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "engine": analyzer.engine_name}

    @app.get("/api/matches", response_model=list[MatchSummary])
    async def list_matches() -> list[MatchSummary]:
        return store.list_matches()

    @app.post("/api/matches", response_model=MatchDetail)
    async def create_match(req: CreateMatchRequest) -> MatchDetail:
        board = chess.Board()
        match = store.create_match(req, initial_fen=board.fen())
        get_tracker(match)
        return match

    @app.get("/api/matches/{match_id}", response_model=MatchDetail)
    async def get_match(match_id: str) -> MatchDetail:
        match = store.get_match(match_id)
        if not match:
            raise HTTPException(status_code=404, detail="Match not found")
        return match

    @app.delete("/api/matches/{match_id}")
    async def delete_match(match_id: str) -> dict[str, bool]:
        trackers.pop(match_id, None)
        match_locks.pop(match_id, None)
        cap = local_cameras.pop(match_id, None)
        if cap is not None:
            cap.release()
        deleted = store.delete_match(match_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Match not found")
        return {"deleted": True}

    @app.post("/api/matches/{match_id}/calibrate")
    async def calibrate_match(match_id: str, req: CalibrationCorners) -> dict[str, Any]:
        async with get_lock(match_id):
            match = store.get_match(match_id)
            if not match:
                raise HTTPException(status_code=404, detail="Match not found")
            tracker = get_tracker(match)
            try:
                tracker.set_calibration(
                    req.corners,
                    orientation=req.orientation,
                    sensitivity=req.sensitivity,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            match.orientation = req.orientation
            match.updated_at = time.time()
            store.save_match(match)
            return {
                "status": "calibrated",
                "corners": tracker.corners,
                "orientation": tracker.orientation,
                "sensitivity": tracker.sensitivity,
            }

    @app.post("/api/matches/{match_id}/reset-reference")
    async def reset_reference(match_id: str) -> dict[str, str]:
        async with get_lock(match_id):
            match = store.get_match(match_id)
            if not match:
                raise HTTPException(status_code=404, detail="Match not found")
            tracker = get_tracker(match)
            tracker.reset_reference()
            return {"status": "reset", "message": "Next stable frame will become the new board baseline."}

    @app.post("/api/matches/{match_id}/frame")
    async def process_frame(match_id: str, req: FrameRequest) -> dict[str, Any]:
        async with get_lock(match_id):
            try:
                return await asyncio.to_thread(
                    _process_frame_sync,
                    match_id,
                    req.frame_b64,
                    req.include_preview,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="Match not found") from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/matches/{match_id}/move", response_model=MatchDetail)
    async def manual_move(match_id: str, req: ManualMoveRequest) -> MatchDetail:
        async with get_lock(match_id):
            match = store.get_match(match_id)
            if not match:
                raise HTTPException(status_code=404, detail="Match not found")

            board = _board_from_match(match)
            raw = req.move.strip()
            move: chess.Move | None = None
            try:
                move = board.parse_san(raw)
            except ValueError:
                try:
                    candidate = chess.Move.from_uci(raw)
                    if candidate in board.legal_moves:
                        move = candidate
                except ValueError:
                    move = None

            if move is None:
                raise HTTPException(status_code=400, detail=f"Illegal or unrecognized move: {raw}")

            updated = await asyncio.to_thread(_apply_and_save_move, match, board, move, 1.0)
            tracker = get_tracker(updated)
            tracker.commit_current_as_reference()
            return updated

    @app.post("/api/matches/{match_id}/undo", response_model=MatchDetail)
    async def undo_move(match_id: str) -> MatchDetail:
        async with get_lock(match_id):
            match = store.get_match(match_id)
            if not match:
                raise HTTPException(status_code=404, detail="Match not found")
            if not match.moves:
                return match

            match.moves.pop()
            board = _board_from_match(match)
            match.current_fen = board.fen()
            match.move_count = len(match.moves)
            eco, opening_name = detect_opening([m.uci for m in match.moves])
            match.opening_eco = eco
            match.opening_name = opening_name
            w_acc, b_acc = compute_player_accuracies(match.moves)
            match.white_accuracy = w_acc
            match.black_accuracy = b_acc
            match.status = "live"
            match.result = "*"
            match.pgn = build_pgn(
                match.moves,
                white_player=match.white_player,
                black_player=match.black_player,
                result=match.result,
                opening_name=match.opening_name,
                opening_eco=match.opening_eco,
            )
            match.updated_at = time.time()
            store.save_match(match)

            tracker = get_tracker(match)
            tracker.reset_reference()
            return match

    @app.post("/api/matches/{match_id}/finish", response_model=MatchDetail)
    async def finish_match(match_id: str, req: FinishMatchRequest) -> MatchDetail:
        async with get_lock(match_id):
            match = store.get_match(match_id)
            if not match:
                raise HTTPException(status_code=404, detail="Match not found")
            match.status = "completed"
            match.result = req.result
            match.pgn = build_pgn(
                match.moves,
                white_player=match.white_player,
                black_player=match.black_player,
                result=match.result,
                opening_name=match.opening_name,
                opening_eco=match.opening_eco,
            )
            match.updated_at = time.time()
            store.save_match(match)
            return match

    @app.post("/api/matches/{match_id}/demo-step")
    async def demo_step(match_id: str, req: DemoStepRequest) -> dict[str, Any]:
        """
        Simulate a physical move on a virtual camera feed and run it through
        the real OpenCV BoardVisionTracker so users can preview live CV detection
        without setting up a physical board first.
        """
        async with get_lock(match_id):
            match = store.get_match(match_id)
            if not match:
                raise HTTPException(status_code=404, detail="Match not found")

            tracker = get_tracker(match)
            board = _board_from_match(match)

            # Ensure baseline reference image exists for the current board position
            if tracker.reference_warped is None:
                base_img = render_board_image(
                    board,
                    orientation=match.orientation,
                    corners=tracker.corners,
                )
                tracker.process_frame(base_img, board, include_preview=False)

            if req.simulate_hand:
                hand_img = render_board_image(
                    board,
                    orientation=match.orientation,
                    corners=tracker.corners,
                    add_hand_occlusion=True,
                )
                vision = tracker.process_frame(hand_img, board, include_preview=True)
                return {
                    "camera_jpeg_b64": encode_jpeg_b64(hand_img),
                    "vision": {
                        "status": vision.status,
                        "message": vision.message,
                        "move_uci": vision.move_uci,
                        "move_san": vision.move_san,
                        "confidence": vision.confidence,
                        "changed_squares": vision.changed_squares,
                        "warped_jpeg_b64": vision.warped_jpeg_b64,
                    },
                    "match": match.model_dump(),
                }

            # Pick next move from scripted demo game or fallback to strongest engine move
            ply_idx = len(match.moves)
            next_move: chess.Move | None = None
            if ply_idx < len(DEMO_GAME_UCI):
                candidate = chess.Move.from_uci(DEMO_GAME_UCI[ply_idx])
                if candidate in board.legal_moves:
                    next_move = candidate
            if next_move is None and not board.is_game_over():
                ev = await asyncio.to_thread(analyzer.evaluate_position, board)
                next_move = ev.best_move

            if next_move is None:
                cam_img = render_board_image(board, orientation=match.orientation, corners=tracker.corners)
                return {
                    "camera_jpeg_b64": encode_jpeg_b64(cam_img),
                    "vision": {
                        "status": "idle",
                        "message": "Game is over — no more moves to simulate.",
                        "move_uci": None,
                        "move_san": None,
                        "confidence": 0.0,
                        "changed_squares": [],
                        "warped_jpeg_b64": None,
                    },
                    "match": match.model_dump(),
                }

            board_next = board.copy()
            board_next.push(next_move)
            cam_img = render_board_image(
                board_next,
                orientation=match.orientation,
                corners=tracker.corners,
            )
            cam_b64 = encode_jpeg_b64(cam_img)

            # Feed enough frames to pass stability check cleanly
            result_payload: dict[str, Any] = {}
            for _ in range(tracker.required_stable_frames):
                result_payload = await asyncio.to_thread(
                    _process_frame_sync,
                    match_id,
                    cam_b64,
                    True,
                )
                if result_payload["vision"]["status"] == "move_detected":
                    break

            result_payload["camera_jpeg_b64"] = cam_b64
            return result_payload

    @app.post("/api/matches/{match_id}/local-camera/start")
    async def start_local_camera(match_id: str, req: LocalCameraStartRequest) -> dict[str, Any]:
        async with get_lock(match_id):
            match = store.get_match(match_id)
            if not match:
                raise HTTPException(status_code=404, detail="Match not found")
            prev_cap = local_cameras.pop(match_id, None)
            if prev_cap is not None:
                prev_cap.release()

            src: int | str = int(req.source) if req.source.strip().isdigit() else req.source.strip()

            def _open_cap() -> Any:
                cap = cv2.VideoCapture(src)
                if not cap.isOpened():
                    cap.release()
                    return None
                ok, _ = cap.read()
                if not ok:
                    cap.release()
                    return None
                return cap

            cap = await asyncio.to_thread(_open_cap)
            if cap is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Could not open camera source '{req.source}'. "
                        "Check macOS Camera permissions for Terminal/IDE, try index 1, "
                        "or enter an IP camera stream URL."
                    ),
                )
            local_cameras[match_id] = cap
            return {"status": "started", "source": req.source}

    @app.post("/api/matches/{match_id}/local-camera/tick")
    async def tick_local_camera(match_id: str) -> dict[str, Any]:
        async with get_lock(match_id):
            match = store.get_match(match_id)
            if not match:
                raise HTTPException(status_code=404, detail="Match not found")
            cap = local_cameras.get(match_id)
            if cap is None:
                raise HTTPException(status_code=400, detail="Local camera is not active.")

            def _read_and_process() -> dict[str, Any]:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise ValueError("Failed to read frame from local camera.")
                tracker = get_tracker(match)
                board = _board_from_match(match)
                vision = tracker.process_frame(
                    frame,
                    board,
                    include_preview=True,
                    auto_commit_reference=True,
                )
                updated_match = match
                if vision.status == "move_detected" and vision.move_uci:
                    move = chess.Move.from_uci(vision.move_uci)
                    if move in board.legal_moves:
                        updated_match = _apply_and_save_move(
                            match, board, move, confidence=vision.confidence
                        )
                return {
                    "camera_jpeg_b64": encode_jpeg_b64(frame, quality=72),
                    "vision": {
                        "status": vision.status,
                        "message": vision.message,
                        "move_uci": vision.move_uci,
                        "move_san": vision.move_san,
                        "confidence": vision.confidence,
                        "changed_squares": vision.changed_squares,
                        "warped_jpeg_b64": vision.warped_jpeg_b64,
                    },
                    "match": updated_match.model_dump(),
                }

            try:
                return await asyncio.to_thread(_read_and_process)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/matches/{match_id}/local-camera/stop")
    async def stop_local_camera(match_id: str) -> dict[str, str]:
        async with get_lock(match_id):
            cap = local_cameras.pop(match_id, None)
            if cap is not None:
                cap.release()
            return {"status": "stopped"}

    @app.get("/api/stats", response_model=PlayerStats)
    async def get_stats() -> PlayerStats:
        return store.get_player_stats()

    @app.get("/api/puzzles")
    async def get_puzzles(theme: str | None = None) -> dict[str, Any]:
        stats = store.get_player_stats()
        puzzles = recommend_puzzles(stats, theme=theme)
        return {
            "themes": ["All"] + get_all_themes(),
            "recommended_focus": [w["theme"] for w in stats.weakness_themes[:3]],
            "puzzles": [p.model_dump() for p in puzzles],
        }

    @app.post("/api/puzzles/attempt")
    async def submit_puzzle_attempt(req: PuzzleAttemptRequest) -> dict[str, Any]:
        puzzle = next((p for p in PUZZLE_BANK if p.id == req.puzzle_id), None)
        if not puzzle:
            raise HTTPException(status_code=404, detail="Puzzle not found")
        store.record_puzzle_attempt(puzzle.id, puzzle.theme, req.solved)
        return {"recorded": True, "stats": store.get_player_stats().model_dump()}

    @app.websocket("/ws/matches/{match_id}")
    async def live_stream_ws(websocket: WebSocket, match_id: str) -> None:
        match = store.get_match(match_id)
        if not match:
            await websocket.close(code=4004)
            return

        await websocket.accept()
        await websocket.send_json({"type": "init", "match": match.model_dump()})

        try:
            while True:
                raw_text = await websocket.receive_text()
                payload = json.loads(raw_text)
                msg_type = payload.get("type")

                if msg_type == "calibrate":
                    async with get_lock(match_id):
                        m = store.get_match(match_id)
                        if not m:
                            continue
                        tracker = get_tracker(m)
                        corners = payload.get("corners")
                        orientation = payload.get("orientation", m.orientation)
                        sensitivity = payload.get("sensitivity")
                        tracker.set_calibration(
                            corners,
                            orientation=orientation,
                            sensitivity=sensitivity,
                        )
                        m.orientation = orientation
                        m.updated_at = time.time()
                        store.save_match(m)
                        await websocket.send_json(
                            {
                                "type": "calibrated",
                                "corners": tracker.corners,
                                "orientation": tracker.orientation,
                                "sensitivity": tracker.sensitivity,
                            }
                        )
                elif msg_type == "reset_reference":
                    async with get_lock(match_id):
                        m = store.get_match(match_id)
                        if m:
                            get_tracker(m).reset_reference()
                            await websocket.send_json(
                                {"type": "status", "message": "Baseline reset. Hold board clear."}
                            )
                elif msg_type == "frame":
                    image_b64 = payload.get("image", "")
                    include_preview = bool(payload.get("include_preview", True))
                    async with get_lock(match_id):
                        try:
                            res = await asyncio.to_thread(
                                _process_frame_sync,
                                match_id,
                                image_b64,
                                include_preview,
                            )
                            await websocket.send_json({"type": "vision_update", **res})
                        except ValueError as exc:
                            await websocket.send_json({"type": "error", "message": str(exc)})
        except WebSocketDisconnect:
            return

    return app


app = create_app()
