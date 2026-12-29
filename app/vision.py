"""OpenCV perspective warping, occlusion rejection, and legal-move-constrained tracking."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Literal

import chess
import cv2
import numpy as np


WARP_SIZE = 640
SQ_SIZE = WARP_SIZE // 8
INNER_MARGIN = 12  # Ignore outer square borders to tolerate minor calibration jitter

DEFAULT_CORNERS = [
    [0.12, 0.08],
    [0.88, 0.08],
    [0.88, 0.92],
    [0.12, 0.92],
]


@dataclass
class VisionResult:
    status: Literal[
        "calibrated",
        "idle",
        "motion_detected",
        "stabilizing",
        "occluded",
        "move_detected",
        "ambiguous",
    ]
    message: str
    move_uci: str | None = None
    move_san: str | None = None
    confidence: float = 0.0
    changed_squares: list[str] = field(default_factory=list)
    warped_jpeg_b64: str | None = None


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def decode_base64_image(b64_str: str) -> np.ndarray | None:
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    return decode_image_bytes(raw)


def encode_jpeg_b64(img: np.ndarray, quality: int = 75) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _square_to_grid_rc(square: int, orientation: str) -> tuple[int, int]:
    """Map chess.Square (0..63) to top-down warped image (row, col) in 0..7."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    if orientation == "white":
        row = 7 - rank_idx
        col = file_idx
    else:
        row = rank_idx
        col = 7 - file_idx
    return row, col


def _affected_squares(board: chess.Board, move: chess.Move) -> set[int]:
    squares = {move.from_square, move.to_square}
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            # Kingside
            squares.add(chess.square(7, rank))
            squares.add(chess.square(5, rank))
        else:
            # Queenside
            squares.add(chess.square(0, rank))
            squares.add(chess.square(3, rank))
    elif board.is_en_passant(move):
        ep_captured = chess.square(
            chess.square_file(move.to_square),
            chess.square_rank(move.from_square),
        )
        squares.add(ep_captured)
    return squares


class BoardVisionTracker:
    """
    Tracks physical chess moves from a fixed camera feed using:
    1. 4-corner perspective homography into an 8x8 canonical grid
    2. Frame-to-frame motion & hand-occlusion rejection
    3. Legal-move-constrained square-change scoring via python-chess
    """

    def __init__(
        self,
        corners: list[list[float]] | None = None,
        orientation: str = "white",
        required_stable_frames: int = 2,
        motion_threshold: float = 12.0,
        min_square_change: float = 6.5,
        min_move_score: float = 3.2,
        sensitivity: float = 1.0,
    ) -> None:
        self.corners = corners or [list(c) for c in DEFAULT_CORNERS]
        self.orientation = orientation
        self.required_stable_frames = max(1, required_stable_frames)
        self.motion_threshold = motion_threshold
        self.min_square_change = min_square_change
        self.min_move_score = min_move_score
        self.sensitivity = max(0.4, min(2.5, float(sensitivity)))

        self.reference_warped: np.ndarray | None = None
        self.prev_warped: np.ndarray | None = None
        self.stable_count: int = 0
        self.warmup_count: int = 0
        self.occluded_calm_count: int = 0

    def set_calibration(
        self,
        corners: list[list[float]],
        orientation: str = "white",
        sensitivity: float | None = None,
    ) -> None:
        if len(corners) != 4:
            raise ValueError("Calibration requires exactly 4 corners.")
        self.corners = [[float(x), float(y)] for x, y in corners]
        self.orientation = orientation
        if sensitivity is not None:
            self.sensitivity = max(0.4, min(2.5, float(sensitivity)))
        # Reset reference so next frame locks onto the newly calibrated board view
        self.reference_warped = None
        self.prev_warped = None
        self.stable_count = 0
        self.warmup_count = 0
        self.occluded_calm_count = 0

    def reset_reference(self) -> None:
        self.reference_warped = None
        self.prev_warped = None
        self.stable_count = 0
        self.warmup_count = 0
        self.occluded_calm_count = 0

    def commit_current_as_reference(self) -> None:
        if self.prev_warped is not None:
            self.reference_warped = self.prev_warped.copy()
            self.stable_count = 0

    def warp_frame(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        src = np.array([[c[0] * w, c[1] * h] for c in self.corners], dtype=np.float32)
        dst = np.array(
            [[0, 0], [WARP_SIZE - 1, 0], [WARP_SIZE - 1, WARP_SIZE - 1], [0, WARP_SIZE - 1]],
            dtype=np.float32,
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(frame, mat, (WARP_SIZE, WARP_SIZE))

    @staticmethod
    def _to_features(warped: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        edges = cv2.magnitude(gx, gy)
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        return blur, edges, lab[:, :, 1:3]

    @staticmethod
    def _align_small_shift(ref_gray: np.ndarray, cur_img: np.ndarray) -> np.ndarray:
        cur_gray = cv2.GaussianBlur(
            cv2.cvtColor(cur_img, cv2.COLOR_BGR2GRAY).astype(np.float32), (9, 9), 0
        )
        hann = cv2.createHanningWindow((WARP_SIZE, WARP_SIZE), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(ref_gray, cur_gray, hann)
        if response > 0.25 and (0.4 < abs(dx) <= 14.0 or 0.4 < abs(dy) <= 14.0):
            shift_mat = np.float32([[1, 0, -dx], [0, 1, -dy]])
            return cv2.warpAffine(
                cur_img,
                shift_mat,
                (WARP_SIZE, WARP_SIZE),
                borderMode=cv2.BORDER_REPLICATE,
            )
        return cur_img

    def _compute_square_changes(self, ref_img: np.ndarray, cur_img: np.ndarray) -> np.ndarray:
        ref_gray, ref_edge, ref_ab = self._to_features(ref_img)
        aligned_cur = self._align_small_shift(ref_gray, cur_img)
        cur_gray, cur_edge, cur_ab = self._to_features(aligned_cur)

        # Compensate for global ambient brightness & auto-exposure contrast shifts
        ref_mean = float(np.mean(ref_gray))
        ref_std = float(np.std(ref_gray))
        cur_mean = float(np.mean(cur_gray))
        cur_std = float(np.std(cur_gray))
        scale = (ref_std / cur_std) if cur_std > 1.0 else 1.0
        scale = max(0.65, min(1.5, scale))
        cur_gray_adj = np.clip((cur_gray - cur_mean) * scale + ref_mean, 0, 255)

        scores = np.zeros(64, dtype=np.float32)
        for sq in range(64):
            row, col = _square_to_grid_rc(sq, self.orientation)
            y0 = row * SQ_SIZE + INNER_MARGIN
            y1 = (row + 1) * SQ_SIZE - INNER_MARGIN
            x0 = col * SQ_SIZE + INNER_MARGIN
            x1 = (col + 1) * SQ_SIZE - INNER_MARGIN

            # Pool to 8x8 blocks so 1-3px camera shake or focus breathing does not create false diffs
            ref_blk = cv2.resize(ref_gray[y0:y1, x0:x1], (8, 8), interpolation=cv2.INTER_AREA)
            cur_blk = cv2.resize(cur_gray_adj[y0:y1, x0:x1], (8, 8), interpolation=cv2.INTER_AREA)
            g_patch = np.abs(cur_blk - ref_blk)
            g_diff = 0.55 * float(np.mean(g_patch)) + 0.45 * float(np.percentile(g_patch, 85))

            # Compare square-level edge density rather than pixel-exact edge subtraction
            e_diff = abs(
                float(np.mean(cur_edge[y0:y1, x0:x1])) - float(np.mean(ref_edge[y0:y1, x0:x1]))
            )

            # Chroma difference helps spot pieces matching square brightness
            ref_c = cv2.resize(ref_ab[y0:y1, x0:x1], (8, 8), interpolation=cv2.INTER_AREA)
            cur_c = cv2.resize(cur_ab[y0:y1, x0:x1], (8, 8), interpolation=cv2.INTER_AREA)
            c_diff = float(np.mean(np.abs(cur_c - ref_c)))

            scores[sq] = 0.60 * g_diff + 0.25 * (e_diff * 0.45) + 0.15 * c_diff
        return scores

    def process_frame(
        self,
        frame: np.ndarray,
        board: chess.Board,
        include_preview: bool = False,
        auto_commit_reference: bool = True,
    ) -> VisionResult:
        warped = self.warp_frame(frame)
        preview = encode_jpeg_b64(self._draw_grid_overlay(warped)) if include_preview else None

        # Check frame-to-frame motion on blurred frames to ignore sensor noise/flicker
        if self.prev_warped is not None:
            cur_g = cv2.GaussianBlur(
                cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32), (9, 9), 0
            )
            prev_g = cv2.GaussianBlur(
                cv2.cvtColor(self.prev_warped, cv2.COLOR_BGR2GRAY).astype(np.float32), (9, 9), 0
            )
            ambient_shift = float(np.median(cur_g - prev_g))
            frame_delta = float(np.mean(np.abs((cur_g - ambient_shift) - prev_g)))
        else:
            frame_delta = 0.0

        self.prev_warped = warped.copy()

        if self.reference_warped is None:
            # In single-frame mode (tests), lock immediately; in live mode, skip initial camera warm-up/motion
            if self.required_stable_frames == 1:
                self.reference_warped = warped.copy()
                self.stable_count = self.required_stable_frames
                return VisionResult(
                    status="calibrated",
                    message="Board locked and clear — ready to play.",
                    warped_jpeg_b64=preview,
                )
            if frame_delta > self.motion_threshold:
                self.warmup_count = 0
                return VisionResult(
                    status="motion_detected",
                    message="Camera settling — hold board still and clear.",
                    warped_jpeg_b64=preview,
                )
            self.warmup_count += 1
            if self.warmup_count < self.required_stable_frames:
                return VisionResult(
                    status="stabilizing",
                    message=f"Locking clear starting board ({self.warmup_count}/{self.required_stable_frames})...",
                    warped_jpeg_b64=preview,
                )
            self.reference_warped = warped.copy()
            self.stable_count = self.required_stable_frames
            return VisionResult(
                status="calibrated",
                message="Board locked and clear — ready to play.",
                warped_jpeg_b64=preview,
            )

        if frame_delta > self.motion_threshold:
            self.stable_count = 0
            if frame_delta > self.motion_threshold * 1.5:
                self.occluded_calm_count = 0
            return VisionResult(
                status="motion_detected",
                message="Hand or piece movement detected — waiting for board to settle.",
                warped_jpeg_b64=preview,
            )

        self.stable_count += 1
        if self.stable_count < self.required_stable_frames:
            return VisionResult(
                status="stabilizing",
                message=f"Stabilizing board ({self.stable_count}/{self.required_stable_frames})...",
                warped_jpeg_b64=preview,
            )

        eff_sq_thresh = self.min_square_change / self.sensitivity
        eff_move_thresh = self.min_move_score / self.sensitivity

        sq_scores = self._compute_square_changes(self.reference_warped, warped)
        changed_idx = [int(i) for i in np.where(sq_scores >= eff_sq_thresh)[0]]
        changed_names = [chess.square_name(sq) for sq in changed_idx]

        # Too many squares changed -> arm/shadow/camera bump occlusion
        if len(changed_idx) > 10:
            self.occluded_calm_count += 1
            # Before move 1 (ply == 0), if camera settled on a new steady view (e.g. user finished aiming camera),
            # automatically re-lock the clear starting board instead of staying stuck in occluded.
            if board.ply() == 0 and self.occluded_calm_count >= 3:
                self.reference_warped = warped.copy()
                self.occluded_calm_count = 0
                self.stable_count = self.required_stable_frames
                return VisionResult(
                    status="calibrated",
                    message="Board settled & locked! Clear view — ready to play.",
                    warped_jpeg_b64=preview,
                )
            return VisionResult(
                status="occluded",
                message=f"Board occluded ({len(changed_idx)} squares changed). Waiting for clear view.",
                changed_squares=changed_names,
                warped_jpeg_b64=preview,
            )

        self.occluded_calm_count = 0

        if float(np.max(sq_scores)) < eff_sq_thresh:
            return VisionResult(
                status="idle",
                message="Clear view of board — waiting for next move.",
                changed_squares=[],
                warped_jpeg_b64=preview,
            )

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return VisionResult(
                status="idle",
                message="Game is already over.",
                warped_jpeg_b64=preview,
            )

        scored_moves: list[tuple[float, chess.Move]] = []
        all_squares = set(range(64))
        for move in legal_moves:
            affected = _affected_squares(board, move)
            unaffected = list(all_squares - affected)
            aff_vals = sq_scores[list(affected)]
            unaff_vals = sq_scores[unaffected]
            # Reward strong change on affected squares; allow 1 angled-piece overlap outlier
            min_aff = float(np.min(aff_vals))
            mean_aff = float(np.mean(aff_vals))
            sorted_unaff = np.sort(unaff_vals)
            top_unaff = (
                float(np.mean(sorted_unaff[-5:-1]))
                if len(sorted_unaff) >= 5
                else float(np.mean(sorted_unaff))
            )
            mean_unaff = float(np.mean(unaff_vals)) if len(unaff_vals) else 0.0
            score = (0.70 * mean_aff + 0.30 * min_aff) - 0.55 * top_unaff - 0.25 * mean_unaff
            scored_moves.append((score, move))

        scored_moves.sort(key=lambda item: item[0], reverse=True)
        best_score, best_move = scored_moves[0]
        second_score = scored_moves[1][0] if len(scored_moves) > 1 else 0.0

        # If a promotion is detected, all 4 promotion pieces affect the same 2 squares;
        # prefer Queen promotion automatically when visual scores tie.
        if best_move.promotion is not None and len(scored_moves) > 1:
            queen_promo = chess.Move(best_move.from_square, best_move.to_square, promotion=chess.QUEEN)
            if queen_promo in legal_moves:
                best_move = queen_promo
                # Find first non-identical from/to runner-up for confidence margin
                non_promo_runners = [
                    s for s, m in scored_moves
                    if (m.from_square, m.to_square) != (best_move.from_square, best_move.to_square)
                ]
                second_score = non_promo_runners[0] if non_promo_runners else 0.0

        if best_score < eff_move_thresh:
            top_sq_idx = [int(i) for i in np.argsort(sq_scores)[-3:][::-1] if sq_scores[i] >= eff_sq_thresh]
            top_names = [chess.square_name(sq) for sq in top_sq_idx]
            turn_name = "White" if board.turn == chess.WHITE else "Black"
            if include_preview and top_sq_idx:
                preview = encode_jpeg_b64(
                    self._draw_grid_overlay(warped, highlight_squares=set(top_sq_idx))
                )
            msg = (
                f"Saw change on {', '.join(top_names)} — doesn't match a legal {turn_name} move. "
                "Check Flip Orientation / Rotate Grid 90°."
                if top_names
                else "Minor change detected but no clear legal move matched yet."
            )
            return VisionResult(
                status="ambiguous",
                message=msg,
                changed_squares=changed_names,
                warped_jpeg_b64=preview,
            )

        margin = max(0.0, best_score - max(0.0, second_score))
        confidence = round(min(0.99, max(0.50, 0.55 + margin / 35.0)), 2)
        san = board.san(best_move)

        if auto_commit_reference:
            self.reference_warped = warped.copy()
            self.stable_count = 0

        if include_preview:
            hl = _affected_squares(board, best_move)
            preview = encode_jpeg_b64(self._draw_grid_overlay(warped, highlight_squares=hl))

        return VisionResult(
            status="move_detected",
            message=f"Detected move: {san} ({best_move.uci()})",
            move_uci=best_move.uci(),
            move_san=san,
            confidence=confidence,
            changed_squares=changed_names,
            warped_jpeg_b64=preview,
        )

    def _draw_grid_overlay(
        self,
        warped: np.ndarray,
        highlight_squares: set[int] | None = None,
    ) -> np.ndarray:
        overlay = warped.copy()
        if highlight_squares:
            for sq in highlight_squares:
                row, col = _square_to_grid_rc(sq, self.orientation)
                y0, y1 = row * SQ_SIZE, (row + 1) * SQ_SIZE
                x0, x1 = col * SQ_SIZE, (col + 1) * SQ_SIZE
                cv2.rectangle(overlay, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), (0, 215, 255), 3)
        for i in range(1, 8):
            pos = i * SQ_SIZE
            cv2.line(overlay, (pos, 0), (pos, WARP_SIZE), (46, 204, 113), 1)
            cv2.line(overlay, (0, pos), (WARP_SIZE, pos), (46, 204, 113), 1)
        # Draw file/rank coordinates so user can verify physical vs digital board alignment
        files = "abcdefgh" if self.orientation == "white" else "hgfedcba"
        ranks = "87654321" if self.orientation == "white" else "12345678"
        for i in range(8):
            cv2.putText(
                overlay,
                files[i],
                (i * SQ_SIZE + 6, WARP_SIZE - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 160),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                ranks[i],
                (6, i * SQ_SIZE + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 160),
                2,
                cv2.LINE_AA,
            )
        return overlay


def render_board_image(
    board: chess.Board,
    orientation: str = "white",
    width: int = 960,
    height: int = 720,
    corners: list[list[float]] | None = None,
    add_hand_occlusion: bool = False,
    brightness_offset: int = 0,
) -> np.ndarray:
    """
    Render a realistic top-down or perspective-warped physical chessboard image
    for demo streaming and automated vision tests.
    """
    board_canvas = np.zeros((WARP_SIZE, WARP_SIZE, 3), dtype=np.uint8)
    light_sq = (182, 217, 238)  # BGR warm wood cream
    dark_sq = (82, 128, 168)    # BGR warm walnut

    for row in range(8):
        for col in range(8):
            # Standard board coloring: a1 is dark, h1 is light
            if orientation == "white":
                rank_idx = 7 - row
                file_idx = col
            else:
                rank_idx = row
                file_idx = 7 - col
            is_light = (file_idx + rank_idx) % 2 == 1
            color = light_sq if is_light else dark_sq
            y0, y1 = row * SQ_SIZE, (row + 1) * SQ_SIZE
            x0, x1 = col * SQ_SIZE, (col + 1) * SQ_SIZE
            board_canvas[y0:y1, x0:x1] = color

            sq = chess.square(file_idx, rank_idx)
            piece = board.piece_at(sq)
            if piece is not None:
                cx = x0 + SQ_SIZE // 2
                cy = y0 + SQ_SIZE // 2
                _draw_synthetic_piece(board_canvas, cx, cy, piece)

    if add_hand_occlusion:
        # Draw a simulated hand/arm crossing the middle of the board
        cv2.rectangle(board_canvas, (180, 120), (470, 520), (140, 175, 220), -1)
        cv2.circle(board_canvas, (325, 280), 95, (130, 165, 210), -1)

    if brightness_offset != 0:
        board_canvas = np.clip(board_canvas.astype(np.int16) + brightness_offset, 0, 255).astype(np.uint8)

    # Project onto a 960x720 table background using corners
    bg = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
    target_corners = corners or DEFAULT_CORNERS
    src = np.array(
        [[0, 0], [WARP_SIZE - 1, 0], [WARP_SIZE - 1, WARP_SIZE - 1], [0, WARP_SIZE - 1]],
        dtype=np.float32,
    )
    dst = np.array([[c[0] * width, c[1] * height] for c in target_corners], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    warped_onto_table = cv2.warpPerspective(board_canvas, mat, (width, height))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst.astype(np.int32), 255)
    bg[mask > 0] = warped_onto_table[mask > 0]
    return bg


def _draw_synthetic_piece(canvas: np.ndarray, cx: int, cy: int, piece: chess.Piece) -> None:
    is_white = piece.color == chess.WHITE
    fill = (242, 240, 232) if is_white else (34, 34, 38)
    border = (40, 40, 45) if is_white else (210, 210, 215)
    text_color = (25, 25, 30) if is_white else (240, 240, 245)

    radius_map = {
        chess.PAWN: 18,
        chess.KNIGHT: 22,
        chess.BISHOP: 22,
        chess.ROOK: 23,
        chess.QUEEN: 26,
        chess.KING: 28,
    }
    r = radius_map[piece.piece_type]
    cv2.circle(canvas, (cx, cy), r, fill, -1)
    cv2.circle(canvas, (cx, cy), r, border, 2)

    # Distinct inner geometry per piece type so different pieces have different edge signatures
    if piece.piece_type == chess.ROOK:
        cv2.rectangle(canvas, (cx - 10, cy - 10), (cx + 10, cy + 10), border, 2)
    elif piece.piece_type == chess.QUEEN:
        cv2.circle(canvas, (cx, cy), 12, border, 2)
    elif piece.piece_type == chess.KING:
        cv2.line(canvas, (cx - 9, cy), (cx + 9, cy), border, 2)
        cv2.line(canvas, (cx, cy - 9), (cx, cy + 9), border, 2)

    label = piece.symbol().upper()
    cv2.putText(
        canvas,
        label,
        (cx - 8, cy + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        text_color,
        2,
        cv2.LINE_AA,
    )
