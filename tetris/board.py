"""Board representation and feature extraction.

A board is an immutable tuple of `HEIGHT` integers; in each integer, bit `x`
(0 .. WIDTH-1) is set when column `x` of that row is filled. Using one int per
row keeps collision tests and line clears fast, which matters because the beam
search evaluates tens of thousands of boards per move.
"""

from .constants import (
    WIDTH, HEIGHT, FULL_ROW, PIECE_ROW_MASKS, PIECE_LX_BOUNDS,
)

EMPTY_BOARD = tuple(0 for _ in range(HEIGHT))


def collides_fast(board, piece, rot, x, y):
    """Bitmask collision test for a piece at (rot, x, y).

    Much faster than building cell tuples: a piece touches only 2-4 rows, and
    each row check is a single shift + AND. This is the engine's hottest path.
    """
    minlx, maxlx = PIECE_LX_BOUNDS[piece][rot]
    if x + minlx < 0 or x + maxlx >= WIDTH:
        return True  # outside the left/right walls
    # x may be negative (rotation kicks); the bound check guarantees no set bit
    # is lost, so a right-shift is safe in that case.
    neg = x < 0
    ax = -x
    for ly, mask in PIECE_ROW_MASKS[piece][rot]:
        ay = y + ly
        if ay >= HEIGHT:
            return True  # below the floor
        if ay >= 0:
            shifted = (mask >> ax) if neg else (mask << x)
            if board[ay] & shifted:
                return True  # overlaps a filled cell
    return False


def place_fast(board, piece, rot, x, y):
    """Return a new board with the piece locked in (no line clearing)."""
    rows = list(board)
    neg = x < 0
    ax = -x
    for ly, mask in PIECE_ROW_MASKS[piece][rot]:
        ay = y + ly
        if 0 <= ay < HEIGHT:
            rows[ay] |= (mask >> ax) if neg else (mask << x)
    return tuple(rows)


def cell_filled(board, x, y):
    """True if (x, y) is out of bounds (wall/floor) or occupied."""
    if x < 0 or x >= WIDTH or y >= HEIGHT:
        return True
    if y < 0:
        return False
    return (board[y] >> x) & 1 == 1


def collides(board, cells):
    """True if any (x, y) cell is out of bounds or overlaps a filled cell."""
    for x, y in cells:
        if x < 0 or x >= WIDTH or y >= HEIGHT:
            return True
        if y >= 0 and (board[y] >> x) & 1:
            return True
    return False


def place(board, cells):
    """Return a new board with `cells` filled in (no line clearing)."""
    rows = list(board)
    for x, y in cells:
        if 0 <= y < HEIGHT:
            rows[y] |= (1 << x)
    return tuple(rows)


def clear_lines(board):
    """Return (new_board, lines_cleared). Full rows are removed and empty rows
    are inserted at the top so the board height stays constant."""
    kept = [row for row in board if row != FULL_ROW]
    cleared = HEIGHT - len(kept)
    if cleared == 0:
        return board, 0
    new_board = tuple([0] * cleared + kept)
    return new_board, cleared


def column_heights(board):
    """Height of each column measured from the floor (0 = empty column)."""
    heights = [0] * WIDTH
    for x in range(WIDTH):
        bit = 1 << x
        for y in range(HEIGHT):
            if board[y] & bit:
                heights[x] = HEIGHT - y
                break
    return heights


def is_perfect_clear(board):
    """True when the whole board is empty."""
    for row in board:
        if row:
            return False
    return True


_FLOOR_BIT = 1 << HEIGHT
_COL_GAP_MASK = _FLOOR_BIT - 1
_ROW_RIGHT_WALL = 1 << (WIDTH + 1)
_ROW_GAP_MASK = (1 << (WIDTH + 1)) - 1


def board_features(board):
    """Compute the positional features used by the evaluator.

    Returns a dict with: heights (list), agg_height, max_height, holes,
    hole_depth, bumpiness, well_sum, well_secondary, row_transitions,
    column_transitions.
    """
    # Transpose to one bitmask per column, visiting only filled cells. For a
    # column, popcount = filled cells and height = rows from floor to the top
    # cell, so holes = height - filled comes for free. Column transitions are
    # accumulated here from the column bits via a vertical bit trick.
    col = [0] * WIDTH
    for y in range(HEIGHT):
        row = board[y]
        while row:
            lsb = row & -row
            col[lsb.bit_length() - 1] |= 1 << y
            row ^= lsb

    heights = [0] * WIDTH
    holes = 0
    hole_depth = 0
    max_height = 0
    column_transitions = 0
    for x in range(WIDTH):
        c = col[x]
        if c == 0:
            column_transitions += 1  # filled floor beneath an empty column
            continue
        top = (c & -c).bit_length() - 1   # smallest set bit = topmost (min y)
        h = HEIGHT - top
        heights[x] = h
        if h > max_height:
            max_height = h
        col_holes = h - c.bit_count()
        if col_holes:
            holes += col_holes
            hole_depth += h  # stack sitting above holes (covered holes are costly)
        full = c | _FLOOR_BIT
        column_transitions += ((full ^ (full >> 1)) & _COL_GAP_MASK).bit_count()

    agg_height = sum(heights)

    bumpiness = 0
    for x in range(WIDTH - 1):
        bumpiness += abs(heights[x] - heights[x + 1])

    # Wells: a column markedly lower than both neighbours. Sum 1+2+..+depth.
    # We also track the single deepest well so the evaluator can leave one well
    # "free" (the Tetris well) while penalising every additional well.
    well_sum = 0
    well_best = 0
    for x in range(WIDTH):
        left = heights[x - 1] if x > 0 else HEIGHT
        right = heights[x + 1] if x < WIDTH - 1 else HEIGHT
        depth = min(left, right) - heights[x]
        if depth > 0:
            cum = depth * (depth + 1) // 2
            well_sum += cum
            if cum > well_best:
                well_best = cum
    well_secondary = well_sum - well_best

    # Line-clear readiness: rows that are full except a single column, grouped by
    # that column. Many such rows sharing one empty column = a clear (ideally a
    # Tetris) is set up. We reward the best column's count, which nudges the AI
    # to build clean Tetris stacks instead of only reacting.
    near_full = {}
    for row in board:
        if row != FULL_ROW and row.bit_count() == WIDTH - 1:
            col = (FULL_ROW ^ row).bit_length() - 1
            near_full[col] = near_full.get(col, 0) + 1
    tetris_ready = max(near_full.values()) if near_full else 0

    return {
        "heights": heights,
        "agg_height": agg_height,
        "max_height": max_height,
        "holes": holes,
        "hole_depth": hole_depth,
        "bumpiness": bumpiness,
        "well_sum": well_sum,
        "well_secondary": well_secondary,
        "tetris_ready": tetris_ready,
        "row_transitions": _row_transitions(board),
        "column_transitions": column_transitions,
    }


def _row_transitions(board):
    """Count horizontal filled<->empty changes; walls count as filled. Empty
    rows are skipped (they contribute no stack transitions). Uses a bordered
    bit trick: one popcount per non-empty row."""
    total = 0
    for row in board:
        if row:
            b = 1 | (row << 1) | _ROW_RIGHT_WALL
            total += ((b ^ (b >> 1)) & _ROW_GAP_MASK).bit_count()
    return total
