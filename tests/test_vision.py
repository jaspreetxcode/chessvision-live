import chess
import cv2
import numpy as np

from app.vision import BoardVisionTracker, render_board_image


def test_perspective_warped_move_sequence_including_castling_and_captures():
    tilted_corners = [
        [0.18, 0.12],
        [0.84, 0.15],
        [0.92, 0.90],
        [0.10, 0.88],
    ]
    tracker = BoardVisionTracker(
        corners=tilted_corners,
        orientation="white",
        required_stable_frames=1,
    )
    board = chess.Board()

    # Initial reference frame
    init_img = render_board_image(board, orientation="white", corners=tilted_corners)
    res0 = tracker.process_frame(init_img, board)
    assert res0.status == "calibrated"

    # Idle frame with slight ambient brightness shift -> should remain idle
    idle_bright = render_board_image(
        board,
        orientation="white",
        corners=tilted_corners,
        brightness_offset=18,
    )
    res_idle = tracker.process_frame(idle_bright, board)
    assert res_idle.status == "idle"

    # Sequence including pawn push, knight dev, capture, and kingside castling
    uci_sequence = [
        "e2e4", "e7e5",
        "g1f3", "b8c6",
        "f1c4", "g8f6",
        "e1g1", "f6e4",
    ]
    for uci in uci_sequence:
        move = chess.Move.from_uci(uci)
        expected_san = board.san(move)
        board.push(move)

        frame = render_board_image(board, orientation="white", corners=tilted_corners)
        res = tracker.process_frame(frame, _board_before(board, move))
        assert res.status == "move_detected", f"Failed on {uci}: {res}"
        assert res.move_uci == uci
        assert res.move_san == expected_san
        assert res.confidence >= 0.5


def test_hand_occlusion_rejected_before_move_detection():
    tracker = BoardVisionTracker(orientation="white", required_stable_frames=1)
    board = chess.Board()
    tracker.process_frame(render_board_image(board, orientation="white"), board)

    # Hand covering board -> must not commit any move
    hand_frame = render_board_image(board, orientation="white", add_hand_occlusion=True)
    res_hand = tracker.process_frame(hand_frame, board)
    assert res_hand.status in ("motion_detected", "occluded")
    assert res_hand.move_uci is None

    # After hand clears and e2e4 is played, tracker detects e2e4 cleanly (requires 1 calm frame after motion)
    board_after = board.copy()
    board_after.push_uci("e2e4")
    clean_frame = render_board_image(board_after, orientation="white")
    res_1 = tracker.process_frame(clean_frame, board)
    # First clean frame after big hand delta may be motion_detected; feed second settled frame
    if res_1.status in ("motion_detected", "stabilizing"):
        res_2 = tracker.process_frame(clean_frame, board)
        assert res_2.status == "move_detected"
        assert res_2.move_uci == "e2e4"
    else:
        assert res_1.status == "move_detected"
        assert res_1.move_uci == "e2e4"


def test_en_passant_and_black_orientation():
    tracker = BoardVisionTracker(orientation="black", required_stable_frames=1)
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    tracker.process_frame(render_board_image(board, orientation="black"), board)

    board_after = board.copy()
    board_after.push_uci("e5d6")
    res = tracker.process_frame(render_board_image(board_after, orientation="black"), board)
    assert res.status == "move_detected"
    assert res.move_uci == "e5d6"
    assert res.move_san == "exd6"


def test_auto_recovers_from_initial_occlusion_when_camera_settles_before_first_move():
    tracker = BoardVisionTracker(orientation="white", required_stable_frames=2)
    board = chess.Board()

    # Simulate initial camera pointing at a blank/dark desk while warming up
    blank = np.full((720, 960, 3), 30, dtype=np.uint8)
    assert tracker.process_frame(blank, board).status == "stabilizing"
    assert tracker.process_frame(blank, board).status == "calibrated"

    # Now user aims camera at the actual chessboard and holds steady
    board_img = render_board_image(board, orientation="white")
    statuses = [tracker.process_frame(board_img, board).status for _ in range(6)]
    assert "calibrated" in statuses
    assert tracker.process_frame(board_img, board).status == "idle"


def test_small_camera_shake_and_autofocus_blur_do_not_trigger_occluded():
    tracker = BoardVisionTracker(orientation="white", required_stable_frames=1)
    board = chess.Board()
    ref_img = render_board_image(board, orientation="white")
    assert tracker.process_frame(ref_img, board).status == "calibrated"

    # Simulate 3px hand-held camera shake + slight focus blur on the same board
    shift_mat = np.float32([[1, 0, 3], [0, 1, -2]])
    shaken = cv2.warpAffine(ref_img, shift_mat, (ref_img.shape[1], ref_img.shape[0]))
    shaken = cv2.GaussianBlur(shaken, (5, 5), 0)
    res_idle = tracker.process_frame(shaken, board)
    assert res_idle.status == "idle"

    # Now play e2e4 under the same 3px camera shake -> must still detect e2e4!
    board_after = board.copy()
    board_after.push_uci("e2e4")
    img_move = render_board_image(board_after, orientation="white")
    shaken_move = cv2.warpAffine(img_move, shift_mat, (img_move.shape[1], img_move.shape[0]))
    res_move = tracker.process_frame(shaken_move, board)
    assert res_move.status == "move_detected"
    assert res_move.move_uci == "e2e4"


def test_single_move_detected_immediately_with_angled_shadow_and_wrong_orientation_diagnostic():
    # Single player move (White only, 1 ply) with slight adjacent-square overlap (like angled 3D piece)
    tracker = BoardVisionTracker(orientation="white", required_stable_frames=1)
    board = chess.Board()
    tracker.process_frame(render_board_image(board, orientation="white"), board)

    b1 = board.copy()
    b1.push_uci("e2e4")
    img_e4 = render_board_image(b1, orientation="white")
    # Add a small shadow/overlap artifact on e5 (behind e4 on angled camera)
    cv2.circle(img_e4, (480 + 30, 315), 14, (60, 60, 60), -1)
    res1 = tracker.process_frame(img_e4, board)
    assert res1.status == "move_detected"
    assert res1.move_uci == "e2e4"

    # If orientation is inverted (camera seeing Black at bottom while set to "white"),
    # White's e2e4 appears on d5/d7 and produces a clear diagnostic message instead of silent idle
    wrong_orient = BoardVisionTracker(orientation="black", required_stable_frames=1)
    wrong_orient.process_frame(render_board_image(board, orientation="white"), board)
    res_wrong = wrong_orient.process_frame(render_board_image(b1, orientation="white"), board)
    assert res_wrong.status == "ambiguous"
    assert "Flip Orientation" in res_wrong.message


def _board_before(board_after: chess.Board, move: chess.Move) -> chess.Board:
    b = board_after.copy()
    b.pop()
    assert move in b.legal_moves
    return b
