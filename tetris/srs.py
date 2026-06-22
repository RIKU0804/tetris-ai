"""SRS rotation (with wall kicks) and T-spin detection."""

from .constants import SHAPES, CW, CCW, kicks_for
from .board import collides_fast, cell_filled


def cells_at(piece, rot, px, py):
    """Absolute (x, y) cells for a piece in rotation `rot` at origin (px, py)."""
    return [(px + lx, py + ly) for (lx, ly) in SHAPES[piece][rot]]


def try_rotate(board, piece, rot, px, py, direction):
    """Attempt an SRS rotation.

    direction: +1 = clockwise, -1 = counter-clockwise.
    Returns (new_rot, nx, ny, kick_index) on success, or None if every kick
    offset collides.
    """
    if piece == "O":
        return None  # O rotation is a no-op for placement purposes
    new_rot = CW[rot] if direction > 0 else CCW[rot]
    table = kicks_for(piece)
    offsets = table.get((rot, new_rot))
    if offsets is None:
        return None
    for idx, (dx, dy) in enumerate(offsets):
        nx, ny = px + dx, py + dy
        if not collides_fast(board, piece, new_rot, nx, ny):
            return new_rot, nx, ny, idx
    return None


# Diagonal corner offsets around the T center, grouped by the direction the
# T points in each rotation state. "front" corners are on the pointing side.
_T_CORNERS = {
    0: {"front": ((-1, -1), (1, -1)), "back": ((-1, 1), (1, 1))},   # points up
    1: {"front": ((1, -1), (1, 1)), "back": ((-1, -1), (-1, 1))},   # points right
    2: {"front": ((-1, 1), (1, 1)), "back": ((-1, -1), (1, -1))},   # points down
    3: {"front": ((-1, -1), (-1, 1)), "back": ((1, -1), (1, 1))},   # points left
}


def tspin_status(board, rot, px, py, kick_index):
    """Classify a just-locked T piece using the 3-corner rule.

    Returns 'full', 'mini', or 'none'. `board` is the state *before* the piece
    is placed (the T's own cells never sit on the diagonal corners).
    The T center is the middle of the 3x3 box: (px + 1, py + 1).
    """
    cx, cy = px + 1, py + 1
    corners = _T_CORNERS[rot]
    front = corners["front"]
    back = corners["back"]
    front_filled = sum(cell_filled(board, cx + dx, cy + dy) for dx, dy in front)
    back_filled = sum(cell_filled(board, cx + dx, cy + dy) for dx, dy in back)
    if front_filled + back_filled < 3:
        return "none"
    # Both front corners filled => full T-spin. The far "fin/TST" kick (index 4)
    # also upgrades a mini to a full T-spin per guideline behaviour.
    if front_filled == 2 or kick_index == 4:
        return "full"
    return "mini"
