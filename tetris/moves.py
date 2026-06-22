"""Placement generation.

`generate_placements` performs a breadth-first search over all reachable
(rotation, x, y) states from the spawn position using the moves a player has:
left, right, soft-drop, rotate CW, rotate CCW (with SRS kicks). Every state
that cannot fall further is a candidate lock position. Reaching a lock position
via a rotation flags it as a possible spin, which is what lets the AI set up
T-spins instead of only hard-dropping into columns.
"""

from collections import deque

from .constants import SPAWN_X, SPAWN_Y, HEIGHT
from .board import collides_fast, place_fast, clear_lines, is_perfect_clear
from .srs import cells_at, try_rotate, tspin_status


class Placement:
    """A concrete lock position for a piece."""

    __slots__ = ("piece", "rot", "x", "y", "cells", "spin")

    def __init__(self, piece, rot, x, y, cells, spin):
        self.piece = piece
        self.rot = rot
        self.x = x
        self.y = y
        self.cells = cells
        self.spin = spin  # 'none' | 'mini' | 'full'

    def __repr__(self):
        return f"Placement({self.piece} rot={self.rot} x={self.x} y={self.y} spin={self.spin})"


def _resting(board, piece, rot, x, y):
    """True if the piece cannot move down one cell from (rot, x, y)."""
    return collides_fast(board, piece, rot, x, y + 1)


def _surface_row(board):
    """Index of the topmost filled row, or HEIGHT if the board is empty."""
    for y in range(HEIGHT):
        if board[y]:
            return y
    return HEIGHT


def generate_placements(board, piece):
    """Return a de-duplicated list of all legal Placements for `piece`.

    Returns an empty list if the piece cannot spawn (board topped out).
    """
    # Top-out is decided at the real spawn position.
    if collides_fast(board, piece, 0, SPAWN_X, SPAWN_Y):
        return []

    # Start the search just above the stack instead of at the spawn row: the
    # whole region above the surface is empty, so all horizontal positions and
    # rotations remain reachable, but we skip walking through dozens of empty
    # rows. This is the single biggest speedup for the placement finder.
    start_y = max(SPAWN_Y, _surface_row(board) - 4)
    start = (0, SPAWN_X, start_y)
    if collides_fast(board, piece, start[0], start[1], start[2]):
        start = (0, SPAWN_X, SPAWN_Y)

    visited = {start}
    queue = deque((start,))
    # key (rot, x, y) -> {"spin": bool, "kick": int}
    candidates = {}

    def consider(state, is_rot, kick_idx):
        rot, x, y = state
        if _resting(board, piece, rot, x, y):
            entry = candidates.get(state)
            if entry is None:
                candidates[state] = {"spin": is_rot, "kick": kick_idx if is_rot else 0}
            elif is_rot:
                entry["spin"] = True
                entry["kick"] = max(entry["kick"], kick_idx)

    consider(start, False, 0)

    while queue:
        rot, x, y = queue.popleft()
        # translations
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y + 1)):
            if not collides_fast(board, piece, rot, nx, ny):
                ns = (rot, nx, ny)
                consider(ns, False, 0)
                if ns not in visited:
                    visited.add(ns)
                    queue.append(ns)
        # rotations (with kicks)
        for direction in (1, -1):
            result = try_rotate(board, piece, rot, x, y, direction)
            if result is not None:
                nr, nx, ny, kick_idx = result
                ns = (nr, nx, ny)
                consider(ns, True, kick_idx)
                if ns not in visited:
                    visited.add(ns)
                    queue.append(ns)

    placements = []
    seen_shapes = set()
    for (rot, x, y), meta in candidates.items():
        cells = tuple(sorted(cells_at(piece, rot, x, y)))
        if piece == "T" and meta["spin"]:
            spin = tspin_status(board, rot, x, y, meta["kick"])
        else:
            spin = "none"
        shape_key = (cells, spin)
        if shape_key in seen_shapes:
            continue
        seen_shapes.add(shape_key)
        placements.append(Placement(piece, rot, x, y, cells, spin))
    return placements


def lock_placement(board, placement):
    """Apply a placement: returns (new_board, lines_cleared, perfect_clear)."""
    filled = place_fast(board, placement.piece, placement.rot,
                        placement.x, placement.y)
    new_board, lines = clear_lines(filled)
    pc = lines > 0 and is_perfect_clear(new_board)
    return new_board, lines, pc
