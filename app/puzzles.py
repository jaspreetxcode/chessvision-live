"""Curated tactical puzzle bank and weakness-based recommendations."""

from __future__ import annotations

from app.models import PlayerStats, PuzzleItem


PUZZLE_BANK: list[PuzzleItem] = [
    PuzzleItem(
        id="puz-fork-1",
        theme="Fork",
        difficulty="Beginner",
        title="Royal Knight Fork",
        description="White to move. Find the knight move that attacks two major targets at once.",
        fen="r3k2r/ppp2ppp/8/3N4/8/8/PPP2PPP/4K3 w kq - 0 1",
        solution_uci=["d5c7"],
        solution_san=["Nxc7+"],
        hint="Look at squares around the Black king that also threaten a rook.",
        explanation="Nxc7+ forks the Black king on e8 and the rook on a8, winning a full rook.",
    ),
    PuzzleItem(
        id="puz-fork-2",
        theme="Fork",
        difficulty="Intermediate",
        title="Diagonal Queen Fork",
        description="White to move. Win material by combining a check with an attack on a corner rook.",
        fen="r3k3/1pp2ppp/8/8/3Q4/8/PPP2PPP/4K3 w q - 0 1",
        solution_uci=["d4e4"],
        solution_san=["Qe4+"],
        hint="Can the queen check the king along the e-file while eyeing a8?",
        explanation="Qe4+ checks the king on e8 and simultaneously attacks the undefended rook on a8.",
    ),
    PuzzleItem(
        id="puz-pin-1",
        theme="Pin / Skewer",
        difficulty="Beginner",
        title="Absolute File Pin",
        description="White to move. Use your rook to immobilize and win Black's queen.",
        fen="4k3/4q3/8/8/8/8/3R4/4K3 w - - 0 1",
        solution_uci=["d2e2"],
        solution_san=["Re2"],
        hint="Align your rook with both the enemy queen and enemy king.",
        explanation="Re2 pins the Black queen on e7 to the king on e8, winning the queen next move.",
    ),
    PuzzleItem(
        id="puz-backrank-1",
        theme="Back-Rank Weakness",
        difficulty="Beginner",
        title="Back-Rank Checkmate",
        description="White to move. Punish Black's unguarded back rank.",
        fen="6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        solution_uci=["d1d8"],
        solution_san=["Rd8#"],
        hint="Black's pawns trap their own king on the 8th rank.",
        explanation="Rd8# delivers an immediate back-rank checkmate because f7, g7, and h7 block the king's escape.",
    ),
    PuzzleItem(
        id="puz-mate-1",
        theme="Checkmate / Mate Threat",
        difficulty="Beginner",
        title="Classic f7 Mate",
        description="White to move. Deliver checkmate in one move.",
        fen="r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        solution_uci=["h5f7"],
        solution_san=["Qxf7#"],
        hint="Both your queen and bishop target the weakest pawn near Black's king.",
        explanation=(
            "Qxf7# is checkmate: the bishop on c4 protects the queen, "
            "and the Black king has no escape squares."
        ),
    ),
    PuzzleItem(
        id="puz-hanging-1",
        theme="Hanging Piece",
        difficulty="Beginner",
        title="Spot the Undefended Knight",
        description="White to move. Black left a piece undefended in the center — capture it safely.",
        fen="r1bqkb1r/pppp1ppp/2n5/4p3/4n3/3P1N2/PPP2PPP/RNBQKB1R w KQkq - 0 5",
        solution_uci=["d3e4"],
        solution_san=["dxe4"],
        hint="Check which Black piece on the 4th rank has zero defenders.",
        explanation="dxe4 cleanly captures the hanging knight on e4, gaining a full piece.",
    ),
    PuzzleItem(
        id="puz-endgame-1",
        theme="Endgame Technique",
        difficulty="Intermediate",
        title="Passed Pawn Breakthrough",
        description="White to move. Force a clear path for your king and pawn to promote.",
        fen="8/p7/8/1P6/K7/8/8/6k1 w - - 0 1",
        solution_uci=["b5b6"],
        solution_san=["b6"],
        hint="Sacrifice or push the pawn forward so your king steps onto b6 after the trade.",
        explanation="b6! forces axb6+, after which Kxb6 clears the path and secures the promotion.",
    ),
    PuzzleItem(
        id="puz-center-1",
        theme="Center Control",
        difficulty="Intermediate",
        title="Central Strike with Tempo",
        description="White to move. Challenge the center immediately while attacking a developed piece.",
        fen="r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 0 4",
        solution_uci=["d2d4"],
        solution_san=["d4"],
        hint="You prepared c3 — now push the d-pawn two squares.",
        explanation="d4 claims the center and attacks the bishop on c5, seizing space and initiative.",
    ),
    PuzzleItem(
        id="puz-safety-1",
        theme="King Safety / Castling",
        difficulty="Beginner",
        title="Secure the King Early",
        description="White to move. Bring your king out of the center and activate your kingside rook.",
        fen="r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        solution_uci=["e1g1"],
        solution_san=["O-O"],
        hint="Both kingside minor pieces are developed — tuck the king away.",
        explanation="O-O castles the king to safety and brings the h1 rook into the game toward e1.",
    ),
]


def get_all_themes() -> list[str]:
    seen: list[str] = []
    for p in PUZZLE_BANK:
        if p.theme not in seen:
            seen.append(p.theme)
    return seen


def recommend_puzzles(stats: PlayerStats, theme: str | None = None) -> list[PuzzleItem]:
    if theme and theme != "All":
        return [p for p in PUZZLE_BANK if p.theme == theme]

    weakness_rank = {
        item["theme"]: idx for idx, item in enumerate(stats.weakness_themes)
    }
    return sorted(
        PUZZLE_BANK,
        key=lambda p: (weakness_rank.get(p.theme, 999), p.difficulty != "Beginner", p.id),
    )
