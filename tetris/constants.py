"""Tetris constants: board dimensions, SRS piece shapes, and SRS kick tables.

Coordinate system
-----------------
- x grows to the right (0 .. WIDTH-1)
- y grows downward (0 = top of the 40-row buffer, HEIGHT-1 = floor)
- Each rotation state is stored explicitly as a tuple of (x, y) cells inside a
  local bounding box, matching the canonical SRS shapes. Rotation is performed
  by switching to the target state's cells and then applying kick offsets.

Rotation states: 0 = spawn, 1 = R (cw from spawn), 2 = 180, 3 = L (ccw).
"""

WIDTH = 10
HEIGHT = 40          # total rows (with hidden buffer above the visible field)
VISIBLE_HEIGHT = 20  # rows actually shown to the player
SPAWN_X = 3          # local box origin column at spawn
# Spawn just above the top of the visible field so that a stack reaching the
# playfield ceiling causes a realistic top-out (rather than filling all 40 rows).
SPAWN_Y = HEIGHT - VISIBLE_HEIGHT - 2  # = 18

FULL_ROW = (1 << WIDTH) - 1
EMPTY_ROW = 0

PIECES = ("I", "O", "T", "S", "Z", "J", "L")

# Each piece -> 4 rotation states -> tuple of (x, y) cells in local box coords.
SHAPES = {
    "I": (
        ((0, 1), (1, 1), (2, 1), (3, 1)),
        ((2, 0), (2, 1), (2, 2), (2, 3)),
        ((0, 2), (1, 2), (2, 2), (3, 2)),
        ((1, 0), (1, 1), (1, 2), (1, 3)),
    ),
    "O": (
        ((1, 0), (2, 0), (1, 1), (2, 1)),
        ((1, 0), (2, 0), (1, 1), (2, 1)),
        ((1, 0), (2, 0), (1, 1), (2, 1)),
        ((1, 0), (2, 0), (1, 1), (2, 1)),
    ),
    "T": (
        ((1, 0), (0, 1), (1, 1), (2, 1)),
        ((1, 0), (1, 1), (2, 1), (1, 2)),
        ((0, 1), (1, 1), (2, 1), (1, 2)),
        ((1, 0), (0, 1), (1, 1), (1, 2)),
    ),
    "S": (
        ((1, 0), (2, 0), (0, 1), (1, 1)),
        ((1, 0), (1, 1), (2, 1), (2, 2)),
        ((1, 1), (2, 1), (0, 2), (1, 2)),
        ((0, 0), (0, 1), (1, 1), (1, 2)),
    ),
    "Z": (
        ((0, 0), (1, 0), (1, 1), (2, 1)),
        ((2, 0), (1, 1), (2, 1), (1, 2)),
        ((0, 1), (1, 1), (1, 2), (2, 2)),
        ((1, 0), (0, 1), (1, 1), (0, 2)),
    ),
    "J": (
        ((0, 0), (0, 1), (1, 1), (2, 1)),
        ((1, 0), (2, 0), (1, 1), (1, 2)),
        ((0, 1), (1, 1), (2, 1), (2, 2)),
        ((1, 0), (1, 1), (0, 2), (1, 2)),
    ),
    "L": (
        ((2, 0), (0, 1), (1, 1), (2, 1)),
        ((1, 0), (1, 1), (1, 2), (2, 2)),
        ((0, 1), (1, 1), (2, 1), (0, 2)),
        ((0, 0), (1, 0), (1, 1), (1, 2)),
    ),
}

# Number of distinct rotation states worth generating (O is rotationally trivial).
ROTATION_COUNT = {p: (1 if p == "O" else 4) for p in PIECES}

# SRS kick tables. Keys are (from_state, to_state); values are ordered (dx, dy)
# offsets to try. y is downward (already converted from the y-up wiki tables).
KICKS_JLSTZ = {
    (0, 1): ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)),
    (1, 0): ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2)),
    (1, 2): ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2)),
    (2, 1): ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)),
    (2, 3): ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2)),
    (3, 2): ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)),
    (3, 0): ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)),
    (0, 3): ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2)),
}

KICKS_I = {
    (0, 1): ((0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)),
    (1, 0): ((0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)),
    (1, 2): ((0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)),
    (2, 1): ((0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)),
    (2, 3): ((0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)),
    (3, 2): ((0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)),
    (3, 0): ((0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)),
    (0, 3): ((0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)),
}

KICKS_O = {k: ((0, 0),) for k in KICKS_JLSTZ}

# Clockwise / counter-clockwise next-state lookup.
CW = {0: 1, 1: 2, 2: 3, 3: 0}
CCW = {0: 3, 3: 2, 2: 1, 1: 0}

# Display colors (R, G, B) for each piece, plus board background / ghost.
COLORS = {
    "I": (45, 198, 222),
    "O": (240, 200, 40),
    "T": (160, 80, 200),
    "S": (90, 200, 90),
    "Z": (220, 70, 80),
    "J": (60, 110, 220),
    "L": (230, 140, 50),
    "ghost": (70, 78, 92),
    "empty": (20, 22, 30),
    "grid": (32, 36, 48),
}


def kicks_for(piece):
    """Return the kick table appropriate for a piece type."""
    if piece == "I":
        return KICKS_I
    if piece == "O":
        return KICKS_O
    return KICKS_JLSTZ


def _build_mask_tables():
    """Precompute, per (piece, rotation), the occupied cells as a tuple of
    (row_offset, column_bitmask) at x=0, plus the (min, max) local column. This
    lets collision/placement run as a few integer shifts+ANDs instead of
    rebuilding and iterating cell-tuple lists millions of times."""
    row_masks = {}
    lx_bounds = {}
    for piece in PIECES:
        masks_per_rot = []
        bounds_per_rot = []
        for rot in range(4):
            cells = SHAPES[piece][rot]
            rows = {}
            for (lx, ly) in cells:
                rows[ly] = rows.get(ly, 0) | (1 << lx)
            masks_per_rot.append(tuple(sorted(rows.items())))
            xs = [lx for (lx, _) in cells]
            bounds_per_rot.append((min(xs), max(xs)))
        row_masks[piece] = tuple(masks_per_rot)
        lx_bounds[piece] = tuple(bounds_per_rot)
    return row_masks, lx_bounds


# PIECE_ROW_MASKS[piece][rot] -> ((row_offset, mask_at_x0), ...)
# PIECE_LX_BOUNDS[piece][rot] -> (min_local_x, max_local_x)
PIECE_ROW_MASKS, PIECE_LX_BOUNDS = _build_mask_tables()
