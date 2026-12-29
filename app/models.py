"""Pydantic schemas and SQLite persistence for matches, moves, and puzzle progress."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


Classification = Literal["Best", "Excellent", "Good", "Inaccuracy", "Mistake", "Blunder"]
Orientation = Literal["white", "black"]
MatchStatus = Literal["live", "completed"]


class MoveRecord(BaseModel):
    ply: int
    move_number: int
    color: Literal["white", "black"]
    san: str
    uci: str
    fen_before: str
    fen_after: str
    eval_before_cp: int = 0
    eval_after_cp: int = 0
    best_move_uci: str | None = None
    best_move_san: str | None = None
    cp_loss: int = 0
    classification: Classification = "Good"
    strategy_tag: str = "Development"
    insight: str = ""
    confidence: float = 1.0
    timestamp: float = Field(default_factory=time.time)


class MatchSummary(BaseModel):
    id: str
    title: str
    white_player: str
    black_player: str
    orientation: Orientation = "white"
    status: MatchStatus = "live"
    result: str = "*"
    opening_eco: str = ""
    opening_name: str = "Starting Position"
    white_accuracy: float = 100.0
    black_accuracy: float = 100.0
    move_count: int = 0
    created_at: float
    updated_at: float


class MatchDetail(MatchSummary):
    current_fen: str
    pgn: str = ""
    moves: list[MoveRecord] = Field(default_factory=list)


class CreateMatchRequest(BaseModel):
    title: str = "Home Board Match"
    white_player: str = "White"
    black_player: str = "Black"
    orientation: Orientation = "white"


class ManualMoveRequest(BaseModel):
    move: str  # SAN or UCI


class FinishMatchRequest(BaseModel):
    result: Literal["1-0", "0-1", "1/2-1/2", "*"] = "*"


class CalibrationCorners(BaseModel):
    # Normalized [0, 1] coordinates in order: top-left, top-right, bottom-right, bottom-left
    corners: list[list[float]]
    orientation: Orientation = "white"
    sensitivity: float = 1.0


class PuzzleItem(BaseModel):
    id: str
    theme: str
    difficulty: Literal["Beginner", "Intermediate", "Advanced"]
    title: str
    description: str
    fen: str
    solution_uci: list[str]
    solution_san: list[str]
    hint: str
    explanation: str


class PuzzleAttemptRequest(BaseModel):
    puzzle_id: str
    solved: bool


class PlayerStats(BaseModel):
    total_matches: int
    completed_matches: int
    total_moves: int
    average_accuracy: float
    classification_counts: dict[str, int]
    weakness_themes: list[dict[str, Any]]
    top_openings: list[dict[str, Any]]
    phase_accuracy: dict[str, float]
    puzzles_attempted: int
    puzzles_solved: int


DEFAULT_DB_PATH = Path(os.environ.get("CHESSVISION_DB_PATH", "data/chessvision.db"))


class MatchStore:
    """SQLite persistence for matches, move logs, and puzzle progress."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS matches (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    white_player TEXT NOT NULL,
                    black_player TEXT NOT NULL,
                    orientation TEXT NOT NULL DEFAULT 'white',
                    status TEXT NOT NULL DEFAULT 'live',
                    result TEXT NOT NULL DEFAULT '*',
                    opening_eco TEXT NOT NULL DEFAULT '',
                    opening_name TEXT NOT NULL DEFAULT 'Starting Position',
                    white_accuracy REAL NOT NULL DEFAULT 100.0,
                    black_accuracy REAL NOT NULL DEFAULT 100.0,
                    current_fen TEXT NOT NULL,
                    pgn TEXT NOT NULL DEFAULT '',
                    moves_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS puzzle_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    puzzle_id TEXT NOT NULL,
                    theme TEXT NOT NULL,
                    solved INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def create_match(self, req: CreateMatchRequest, initial_fen: str) -> MatchDetail:
        now = time.time()
        match_id = uuid.uuid4().hex[:12]
        match = MatchDetail(
            id=match_id,
            title=req.title,
            white_player=req.white_player,
            black_player=req.black_player,
            orientation=req.orientation,
            status="live",
            result="*",
            opening_eco="",
            opening_name="Starting Position",
            white_accuracy=100.0,
            black_accuracy=100.0,
            move_count=0,
            current_fen=initial_fen,
            pgn="",
            moves=[],
            created_at=now,
            updated_at=now,
        )
        self.save_match(match)
        return match

    def save_match(self, match: MatchDetail) -> None:
        moves_json = json.dumps([m.model_dump() for m in match.moves])
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO matches (
                    id, title, white_player, black_player, orientation, status,
                    result, opening_eco, opening_name, white_accuracy, black_accuracy,
                    current_fen, pgn, moves_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    white_player=excluded.white_player,
                    black_player=excluded.black_player,
                    orientation=excluded.orientation,
                    status=excluded.status,
                    result=excluded.result,
                    opening_eco=excluded.opening_eco,
                    opening_name=excluded.opening_name,
                    white_accuracy=excluded.white_accuracy,
                    black_accuracy=excluded.black_accuracy,
                    current_fen=excluded.current_fen,
                    pgn=excluded.pgn,
                    moves_json=excluded.moves_json,
                    updated_at=excluded.updated_at
                """,
                (
                    match.id,
                    match.title,
                    match.white_player,
                    match.black_player,
                    match.orientation,
                    match.status,
                    match.result,
                    match.opening_eco,
                    match.opening_name,
                    match.white_accuracy,
                    match.black_accuracy,
                    match.current_fen,
                    match.pgn,
                    moves_json,
                    match.created_at,
                    match.updated_at,
                ),
            )

    def get_match(self, match_id: str) -> MatchDetail | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
        if not row:
            return None
        return self._row_to_detail(row)

    def list_matches(self) -> list[MatchSummary]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM matches ORDER BY updated_at DESC").fetchall()
        summaries: list[MatchSummary] = []
        for row in rows:
            moves = json.loads(row["moves_json"])
            summaries.append(
                MatchSummary(
                    id=row["id"],
                    title=row["title"],
                    white_player=row["white_player"],
                    black_player=row["black_player"],
                    orientation=row["orientation"],
                    status=row["status"],
                    result=row["result"],
                    opening_eco=row["opening_eco"],
                    opening_name=row["opening_name"],
                    white_accuracy=row["white_accuracy"],
                    black_accuracy=row["black_accuracy"],
                    move_count=len(moves),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
            )
        return summaries

    def delete_match(self, match_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM matches WHERE id = ?", (match_id,))
            return cur.rowcount > 0

    def record_puzzle_attempt(self, puzzle_id: str, theme: str, solved: bool) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO puzzle_attempts (puzzle_id, theme, solved, created_at) VALUES (?, ?, ?, ?)",
                (puzzle_id, theme, 1 if solved else 0, time.time()),
            )

    def get_player_stats(self) -> PlayerStats:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM matches").fetchall()
            puzzle_rows = conn.execute("SELECT solved FROM puzzle_attempts").fetchall()

        total_matches = len(rows)
        completed_matches = sum(1 for r in rows if r["status"] == "completed")
        total_moves = 0
        accuracies: list[float] = []
        class_counts: dict[str, int] = {
            "Best": 0,
            "Excellent": 0,
            "Good": 0,
            "Inaccuracy": 0,
            "Mistake": 0,
            "Blunder": 0,
        }
        theme_mistakes: dict[str, dict[str, Any]] = {}
        openings: dict[str, dict[str, Any]] = {}
        phase_losses: dict[str, list[int]] = {"Opening": [], "Middlegame": [], "Endgame": []}

        for row in rows:
            moves = [MoveRecord(**m) for m in json.loads(row["moves_json"])]
            if moves:
                accuracies.append(row["white_accuracy"])
                accuracies.append(row["black_accuracy"])
            op_name = row["opening_name"] or "Unknown Opening"
            op_entry = openings.setdefault(
                op_name,
                {"opening_name": op_name, "eco": row["opening_eco"], "games": 0, "avg_accuracy": 0.0, "_accs": []},
            )
            op_entry["games"] += 1
            op_entry["_accs"].append((row["white_accuracy"] + row["black_accuracy"]) / 2.0)

            for m in moves:
                total_moves += 1
                class_counts[m.classification] = class_counts.get(m.classification, 0) + 1
                if m.move_number <= 10:
                    phase_losses["Opening"].append(m.cp_loss)
                elif m.move_number <= 28:
                    phase_losses["Middlegame"].append(m.cp_loss)
                else:
                    phase_losses["Endgame"].append(m.cp_loss)

                if m.classification in ("Inaccuracy", "Mistake", "Blunder"):
                    entry = theme_mistakes.setdefault(
                        m.strategy_tag,
                        {"theme": m.strategy_tag, "errors": 0, "total_cp_loss": 0, "blunders": 0},
                    )
                    entry["errors"] += 1
                    entry["total_cp_loss"] += m.cp_loss
                    if m.classification == "Blunder":
                        entry["blunders"] += 1

        weakness_themes = sorted(
            theme_mistakes.values(),
            key=lambda x: (x["blunders"], x["errors"], x["total_cp_loss"]),
            reverse=True,
        )

        top_openings = []
        for op in openings.values():
            accs = op.pop("_accs")
            op["avg_accuracy"] = round(sum(accs) / len(accs), 1) if accs else 100.0
            top_openings.append(op)
        top_openings.sort(key=lambda x: x["games"], reverse=True)

        phase_accuracy = {}
        for phase, losses in phase_losses.items():
            if not losses:
                phase_accuracy[phase] = 100.0
            else:
                avg_loss = sum(losses) / len(losses)
                phase_accuracy[phase] = round(max(0.0, min(100.0, 100.0 - avg_loss * 0.35)), 1)

        avg_acc = round(sum(accuracies) / len(accuracies), 1) if accuracies else 100.0
        puzzles_attempted = len(puzzle_rows)
        puzzles_solved = sum(int(r["solved"]) for r in puzzle_rows)

        return PlayerStats(
            total_matches=total_matches,
            completed_matches=completed_matches,
            total_moves=total_moves,
            average_accuracy=avg_acc,
            classification_counts=class_counts,
            weakness_themes=weakness_themes,
            top_openings=top_openings[:6],
            phase_accuracy=phase_accuracy,
            puzzles_attempted=puzzles_attempted,
            puzzles_solved=puzzles_solved,
        )

    @staticmethod
    def _row_to_detail(row: sqlite3.Row) -> MatchDetail:
        moves_raw = json.loads(row["moves_json"])
        moves = [MoveRecord(**m) for m in moves_raw]
        return MatchDetail(
            id=row["id"],
            title=row["title"],
            white_player=row["white_player"],
            black_player=row["black_player"],
            orientation=row["orientation"],
            status=row["status"],
            result=row["result"],
            opening_eco=row["opening_eco"],
            opening_name=row["opening_name"],
            white_accuracy=row["white_accuracy"],
            black_accuracy=row["black_accuracy"],
            move_count=len(moves),
            current_fen=row["current_fen"],
            pgn=row["pgn"],
            moves=moves,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
