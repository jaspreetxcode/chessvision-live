"""Opening detection, Stockfish/alpha-beta evaluation, coaching insights, and PGN export."""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass

import chess
import chess.engine
import chess.pgn

from app.models import Classification, MoveRecord


# Curated opening book keyed by space-separated UCI move prefixes -> (ECO, Name)
OPENING_BOOK: dict[str, tuple[str, str]] = {
    "e2e4": ("B00", "King's Pawn Opening"),
    "e2e4 e7e5": ("C20", "King's Pawn Game"),
    "e2e4 e7e5 g1f3 b8c6 f1b5": ("C60", "Ruy Lopez (Spanish Opening)"),
    "e2e4 e7e5 g1f3 b8c6 f1c4": ("C50", "Italian Game"),
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5": ("C50", "Italian Game: Giuoco Piano"),
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6": ("C55", "Italian Game: Two Knights Defense"),
    "e2e4 e7e5 g1f3 b8c6 d2d4": ("C44", "Scotch Game"),
    "e2e4 e7e5 g1f3 g8f6": ("C42", "Petrov's Defense"),
    "e2e4 e7e5 f2f4": ("C30", "King's Gambit"),
    "e2e4 e7e5 b1c3": ("C25", "Vienna Game"),
    "e2e4 c7c5": ("B20", "Sicilian Defense"),
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4": ("B50", "Sicilian Defense: Open"),
    "e2e4 c7c5 c2c3": ("B22", "Sicilian Defense: Alapin Variation"),
    "e2e4 e7e6": ("C00", "French Defense"),
    "e2e4 c7c6": ("B10", "Caro-Kann Defense"),
    "e2e4 d7d5": ("B01", "Scandinavian Defense"),
    "e2e4 g7g6": ("B06", "Modern Defense"),
    "d2d4": ("A40", "Queen's Pawn Opening"),
    "d2d4 d7d5": ("D00", "Queen's Pawn Game"),
    "d2d4 d7d5 c2c4": ("D06", "Queen's Gambit"),
    "d2d4 d7d5 c2c4 e7e6": ("D30", "Queen's Gambit Declined"),
    "d2d4 d7d5 c2c4 c7c6": ("D10", "Slav Defense"),
    "d2d4 d7d5 c2c4 d5c4": ("D20", "Queen's Gambit Accepted"),
    "d2d4 d7d5 c1f4": ("D02", "London System"),
    "d2d4 g8f6 c2c4 g7g6": ("E60", "King's Indian Defense"),
    "d2d4 g8f6 c2c4 e7e6": ("E00", "Indian Defense"),
    "d2d4 g8f6 c1f4": ("A45", "London System (vs Nf6)"),
    "c2c4": ("A10", "English Opening"),
    "g1f3": ("A04", "Reti Opening"),
}

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Piece-square tables from White's perspective (rank 8 at index 0 .. rank 1 at index 7)
PAWN_PST = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 27, 27, 10,  5,  5,
    0,  0,  0, 24, 24,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-22,-22, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0,
]

KNIGHT_PST = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

BISHOP_PST = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

KING_PST = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 30, 10,  0,  0, 10, 30, 20,
]

CENTER_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}


@dataclass
class EngineEval:
    score_cp: int  # From White's perspective
    best_move: chess.Move | None


def detect_opening(uci_moves: list[str]) -> tuple[str, str]:
    best_match = ("", "Starting Position")
    for length in range(1, min(len(uci_moves), 10) + 1):
        key = " ".join(uci_moves[:length])
        if key in OPENING_BOOK:
            best_match = OPENING_BOOK[key]
    return best_match


def static_eval_white_cp(board: chess.Board) -> int:
    if board.is_checkmate():
        return -20000 if board.turn == chess.WHITE else 20000
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0
    for sq, piece in board.piece_map().items():
        val = PIECE_VALUES[piece.piece_type]
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        pst_idx = (7 - rank_idx) * 8 + file_idx if piece.color == chess.WHITE else rank_idx * 8 + file_idx

        bonus = 0
        if piece.piece_type == chess.PAWN:
            bonus = PAWN_PST[pst_idx]
        elif piece.piece_type == chess.KNIGHT:
            bonus = KNIGHT_PST[pst_idx]
        elif piece.piece_type == chess.BISHOP:
            bonus = BISHOP_PST[pst_idx]
        elif piece.piece_type == chess.KING:
            bonus = KING_PST[pst_idx]

        total = val + bonus
        score += total if piece.color == chess.WHITE else -total

    return score


def _order_moves(board: chess.Board) -> list[chess.Move]:
    def move_priority(m: chess.Move) -> int:
        p = 0
        if board.is_capture(m):
            victim = board.piece_at(m.to_square)
            attacker = board.piece_at(m.from_square)
            v_val = PIECE_VALUES[victim.piece_type] if victim else 100
            a_val = PIECE_VALUES[attacker.piece_type] if attacker else 100
            p += 1000 + v_val - a_val // 10
        if m.promotion:
            p += 800
        if board.gives_check(m):
            p += 400
        if m.to_square in CENTER_SQUARES:
            p += 50
        return p

    return sorted(board.legal_moves, key=move_priority, reverse=True)


def _alphabeta(board: chess.Board, depth: int, alpha: int, beta: int, maximizing: bool) -> int:
    if depth == 0 or board.is_game_over():
        return static_eval_white_cp(board)

    moves = _order_moves(board)
    if maximizing:
        best = -100000
        for m in moves:
            board.push(m)
            val = _alphabeta(board, depth - 1, alpha, beta, False)
            board.pop()
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if beta <= alpha:
                break
        return best
    else:
        best = 100000
        for m in moves:
            board.push(m)
            val = _alphabeta(board, depth - 1, alpha, beta, True)
            board.pop()
            if val < best:
                best = val
            if best < beta:
                beta = best
            if beta <= alpha:
                break
        return best


def _fallback_evaluate(board: chess.Board, depth: int = 2) -> EngineEval:
    if board.is_game_over():
        return EngineEval(score_cp=static_eval_white_cp(board), best_move=None)

    maximizing = board.turn == chess.WHITE
    moves = _order_moves(board)
    best_move = moves[0]
    best_score = -100000 if maximizing else 100000
    alpha, beta = -100000, 100000

    for m in moves:
        board.push(m)
        val = _alphabeta(board, depth - 1, alpha, beta, not maximizing)
        board.pop()
        if maximizing:
            if val > best_score:
                best_score = val
                best_move = m
            alpha = max(alpha, best_score)
        else:
            if val < best_score:
                best_score = val
                best_move = m
            beta = min(beta, best_score)

    return EngineEval(score_cp=best_score, best_move=best_move)


class ChessAnalyzer:
    """
    Analyzes live or completed chess moves using Stockfish (if installed)
    or the built-in alpha-beta evaluator, tagging openings, strategic motifs,
    and coaching insights.
    """

    def __init__(self, stockfish_path: str | None = None, search_time: float = 0.08) -> None:
        self.stockfish_path = stockfish_path or os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")
        self.search_time = search_time
        self.engine_name = "Stockfish" if self.stockfish_path else "Built-in AlphaBeta Engine"

    def evaluate_position(self, board: chess.Board) -> EngineEval:
        if self.stockfish_path:
            try:
                with chess.engine.SimpleEngine.popen_uci(self.stockfish_path) as engine:
                    info = engine.analyse(board, chess.engine.Limit(time=self.search_time))
                    score = info["score"].white().score(mate_score=20000)
                    pv = info.get("pv") or []
                    best_move = pv[0] if pv else None
                    return EngineEval(score_cp=int(score or 0), best_move=best_move)
            except Exception:
                pass
        return _fallback_evaluate(board, depth=2)

    def analyze_move(
        self,
        board_before: chess.Board,
        move: chess.Move,
        ply: int,
        confidence: float = 1.0,
    ) -> MoveRecord:
        san = board_before.san(move)
        mover_color = board_before.turn
        move_number = (ply + 1) // 2
        fen_before = board_before.fen()

        eval_before = self.evaluate_position(board_before)
        best_move = eval_before.best_move or move
        best_move_san = board_before.san(best_move)

        board_after = board_before.copy()
        board_after.push(move)
        fen_after = board_after.fen()

        eval_after = self.evaluate_position(board_after)

        # Centipawn loss from the mover's perspective
        if mover_color == chess.WHITE:
            cp_loss = max(0, eval_before.score_cp - eval_after.score_cp)
        else:
            cp_loss = max(0, eval_after.score_cp - eval_before.score_cp)

        if move == best_move:
            cp_loss = 0

        classification = classify_cp_loss(cp_loss, is_best=(move == best_move))
        strategy_tag = infer_strategy_tag(board_before, board_after, move, best_move, classification)
        insight = build_coaching_insight(
            board_before=board_before,
            board_after=board_after,
            played_move=move,
            played_san=san,
            best_move=best_move,
            best_san=best_move_san,
            cp_loss=cp_loss,
            classification=classification,
            strategy_tag=strategy_tag,
        )

        return MoveRecord(
            ply=ply,
            move_number=move_number,
            color="white" if mover_color == chess.WHITE else "black",
            san=san,
            uci=move.uci(),
            fen_before=fen_before,
            fen_after=fen_after,
            eval_before_cp=eval_before.score_cp,
            eval_after_cp=eval_after.score_cp,
            best_move_uci=best_move.uci(),
            best_move_san=best_move_san,
            cp_loss=cp_loss,
            classification=classification,
            strategy_tag=strategy_tag,
            insight=insight,
            confidence=confidence,
        )


def classify_cp_loss(cp_loss: int, is_best: bool = False) -> Classification:
    if is_best or cp_loss <= 10:
        return "Best"
    if cp_loss <= 30:
        return "Excellent"
    if cp_loss <= 65:
        return "Good"
    if cp_loss <= 125:
        return "Inaccuracy"
    if cp_loss <= 250:
        return "Mistake"
    return "Blunder"


def _creates_fork(board_after: chess.Board, mover: chess.Color, sq: int) -> bool:
    attacks = board_after.attacks(sq)
    valuable_targets = 0
    for target_sq in attacks:
        target = board_after.piece_at(target_sq)
        if target and target.color != mover and target.piece_type in (
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
            chess.KING,
        ):
            valuable_targets += 1
    return valuable_targets >= 2


def _creates_pin_or_skewer(board_after: chess.Board, mover: chess.Color, sq: int) -> bool:
    piece = board_after.piece_at(sq)
    if not piece or piece.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        return False
    enemy = not mover
    enemy_king_sq = board_after.king(enemy)
    if enemy_king_sq is not None and board_after.is_pinned(enemy, enemy_king_sq):
        return True
    # Check if any enemy piece is pinned to enemy king
    for esq, ep in board_after.piece_map().items():
        if ep.color == enemy and board_after.is_pinned(enemy, esq):
            return True
    return False


def infer_strategy_tag(
    board_before: chess.Board,
    board_after: chess.Board,
    played_move: chess.Move,
    best_move: chess.Move,
    classification: Classification,
) -> str:
    mover = board_before.turn
    if board_after.is_checkmate():
        return "Checkmate / Mate Threat"
    # Check if best move delivered check/mate
    tmp_best = board_before.copy()
    tmp_best.push(best_move)
    if tmp_best.is_checkmate():
        return "Checkmate / Mate Threat"

    if board_before.is_castling(played_move) or board_before.is_castling(best_move):
        return "King Safety / Castling"

    # Fork detection on played or missed best move
    if _creates_fork(board_after, mover, played_move.to_square) or _creates_fork(
        tmp_best, mover, best_move.to_square
    ):
        return "Fork"

    # Pin / skewer detection
    if _creates_pin_or_skewer(board_after, mover, played_move.to_square) or _creates_pin_or_skewer(
        tmp_best, mover, best_move.to_square
    ):
        return "Pin / Skewer"

    # Hanging piece check: mover landed on attacked & undefended square, or missed free capture
    attacked_by_enemy = board_after.is_attacked_by(not mover, played_move.to_square)
    defended_by_mover = board_after.is_attacked_by(mover, played_move.to_square)
    if attacked_by_enemy and not defended_by_mover and classification in ("Mistake", "Blunder"):
        return "Hanging Piece"

    if (
        board_before.is_capture(best_move)
        and not board_before.is_capture(played_move)
        and classification in ("Mistake", "Blunder")
    ):
        return "Hanging Piece"

    # Back-rank check/mate sensitivity
    enemy_king = board_after.king(not mover)
    if enemy_king is not None and chess.square_rank(enemy_king) in (0, 7) and board_after.is_check():
        return "Back-Rank Weakness"

    # Endgame phase check (few non-pawn pieces)
    non_pawns = sum(
        1 for p in board_before.piece_map().values()
        if p.piece_type not in (chess.KING, chess.PAWN)
    )
    if non_pawns <= 6:
        return "Endgame Technique"

    if played_move.to_square in CENTER_SQUARES or best_move.to_square in CENTER_SQUARES:
        return "Center Control"

    piece = board_before.piece_at(played_move.from_square)
    if piece and piece.piece_type in (chess.KNIGHT, chess.BISHOP) and board_before.fullmove_number <= 10:
        return "Piece Development"

    return "Positional / Tempo"


def build_coaching_insight(
    board_before: chess.Board,
    board_after: chess.Board,
    played_move: chess.Move,
    played_san: str,
    best_move: chess.Move,
    best_san: str,
    cp_loss: int,
    classification: Classification,
    strategy_tag: str,
) -> str:
    if board_after.is_checkmate():
        return f"{played_san} delivers checkmate! Clean finishing blow ({strategy_tag})."

    if classification == "Best":
        if board_before.is_castling(played_move):
            return f"{played_san} is the top engine choice — gets your king to safety and connects the rooks."
        if board_after.is_check():
            return f"{played_san} is the strongest move, seizing the initiative with check ({strategy_tag})."
        return f"{played_san} is the best move in this position, strengthening {strategy_tag.lower()}."

    if classification in ("Excellent", "Good"):
        if played_san == best_san:
            return f"{played_san} is solid ({strategy_tag})."
        return f"{played_san} is solid ({strategy_tag}); {best_san} was slightly sharper ({cp_loss} cp difference)."

    severity = {
        "Inaccuracy": "a slight inaccuracy",
        "Mistake": "a mistake",
        "Blunder": "a critical blunder",
    }[classification]

    reason_hint = {
        "Fork": f"{best_san} creates or prevents a double-attack fork.",
        "Pin / Skewer": f"{best_san} exploits a tactical pin along a rank, file, or diagonal.",
        "Hanging Piece": f"Watch piece safety — {best_san} protects material or captures an undefended piece.",
        "Checkmate / Mate Threat": f"{best_san} creates or defends a decisive mating net.",
        "King Safety / Castling": f"{best_san} prioritizes king safety and rook activation.",
        "Back-Rank Weakness": f"{best_san} addresses back-rank tactical vulnerability.",
        "Center Control": f"{best_san} fights more effectively for central squares.",
        "Piece Development": f"{best_san} develops minor pieces actively toward the center.",
        "Endgame Technique": f"{best_san} activates your king or creates a passed pawn.",
        "Positional / Tempo": f"{best_san} maintains better piece coordination and tempo.",
    }.get(strategy_tag, f"{best_san} keeps a stronger evaluation.")

    return f"{played_san} is {severity} (-{cp_loss} cp, {strategy_tag}). Better was {best_san}: {reason_hint}"


def compute_player_accuracies(moves: list[MoveRecord]) -> tuple[float, float]:
    def acc_for(color: str) -> float:
        losses = [m.cp_loss for m in moves if m.color == color]
        if not losses:
            return 100.0
        # Smooth Chess.com-inspired accuracy formula based on average centipawn loss
        avg_loss = sum(losses) / len(losses)
        score = 103.1668 * math.exp(-0.008 * avg_loss) - 3.1668
        return round(max(5.0, min(100.0, score)), 1)

    return acc_for("white"), acc_for("black")


def build_pgn(
    moves: list[MoveRecord],
    white_player: str,
    black_player: str,
    result: str = "*",
    opening_name: str = "",
    opening_eco: str = "",
) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "ChessVision Live Match"
    game.headers["White"] = white_player
    game.headers["Black"] = black_player
    game.headers["Result"] = result
    if opening_eco:
        game.headers["ECO"] = opening_eco
    if opening_name:
        game.headers["Opening"] = opening_name

    node: chess.pgn.GameNode = game
    board = chess.Board()
    for m in moves:
        move = chess.Move.from_uci(m.uci)
        if move in board.legal_moves:
            node = node.add_variation(move)
            board.push(move)

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)
