import chess

from app.analyzer import ChessAnalyzer, build_pgn, detect_opening
from app.puzzles import PUZZLE_BANK


def test_opening_detection():
    eco, name = detect_opening(["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"])
    assert eco == "C50"
    assert "Italian Game" in name

    eco2, name2 = detect_opening(["d2d4", "d7d5", "c2c4", "e7e6"])
    assert eco2 == "D30"
    assert "Queen's Gambit Declined" in name2


def test_analyzer_flags_blunder_and_gives_better_move():
    analyzer = ChessAnalyzer(stockfish_path=None)
    # Position where Black ignoring the f7 threat (e.g. g7g5) allows Qxf7#.
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    blunder_move = chess.Move.from_uci("g7g5")
    rec = analyzer.analyze_move(board, blunder_move, ply=6)
    assert rec.classification in ("Mistake", "Blunder")
    assert rec.best_move_san != rec.san
    assert len(rec.insight) > 10
    assert rec.strategy_tag


def test_all_puzzles_are_valid_and_legal():
    for p in PUZZLE_BANK:
        board = chess.Board(p.fen)
        assert board.is_valid(), f"Invalid FEN in {p.id}"
        for idx, uci in enumerate(p.solution_uci):
            move = chess.Move.from_uci(uci)
            assert move in board.legal_moves, f"Illegal solution move {uci} in {p.id}"
            assert board.san(move) == p.solution_san[idx], f"SAN mismatch in {p.id}"
            board.push(move)


def test_pgn_builder():
    analyzer = ChessAnalyzer(stockfish_path=None)
    board = chess.Board()
    records = []
    for idx, uci in enumerate(["e2e4", "e7e5", "g1f3"], start=1):
        mv = chess.Move.from_uci(uci)
        records.append(analyzer.analyze_move(board, mv, ply=idx))
        board.push(mv)
    pgn = build_pgn(records, "Alice", "Bob", result="*", opening_name="King's Pawn Game", opening_eco="C20")
    assert '[White "Alice"]' in pgn
    assert "1. e4 e5 2. Nf3" in pgn
