"""Engine + AI sanity tests. Run with pytest, or directly:

    python tests/test_engine.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tetris.constants import WIDTH, HEIGHT, FULL_ROW, PIECES, SPAWN_X, SPAWN_Y
from tetris.board import EMPTY_BOARD, collides, place, clear_lines, board_features
from tetris.srs import cells_at, tspin_status
from tetris.moves import generate_placements, lock_placement
from tetris.randomizer import SevenBag
from tetris.game import Game
from tetris.ai import best_move
from tetris.evaluate import ATTACK


def test_clear_lines_removes_full_rows():
    # Arrange: a board with the bottom two rows full
    rows = [0] * HEIGHT
    rows[HEIGHT - 1] = FULL_ROW
    rows[HEIGHT - 2] = FULL_ROW
    board = tuple(rows)

    # Act
    new_board, cleared = clear_lines(board)

    # Assert
    assert cleared == 2
    assert all(r == 0 for r in new_board)
    assert len(new_board) == HEIGHT


def test_collision_detects_walls_and_floor():
    # Arrange / Act / Assert
    assert collides(EMPTY_BOARD, [(-1, 0)])          # left wall
    assert collides(EMPTY_BOARD, [(WIDTH, 0)])       # right wall
    assert collides(EMPTY_BOARD, [(0, HEIGHT)])      # floor
    assert not collides(EMPTY_BOARD, [(0, 0)])       # open cell


def test_seven_bag_contains_all_pieces():
    # Arrange
    bag = SevenBag(seed=123)

    # Act
    drawn = [bag.next() for _ in range(7)]

    # Assert: one of each piece per bag
    assert sorted(drawn) == sorted(PIECES)


def test_generate_placements_are_all_legal_and_resting():
    # Arrange
    board = EMPTY_BOARD

    # Act
    placements = generate_placements(board, "T")

    # Assert: non-empty, each is collision-free and cannot fall further
    assert placements
    for pl in placements:
        assert not collides(board, pl.cells)
        below = [(x, y + 1) for (x, y) in pl.cells]
        assert collides(board, below)  # resting


def test_tspin_full_detected_from_three_corners():
    # Arrange: T points down (rot 2) at px=3 -> center (4, py+1).
    px, py, rot = 3, 36, 2
    cx, cy = px + 1, py + 1
    rows = [0] * HEIGHT
    for (fx, fy) in [(cx - 1, cy + 1), (cx + 1, cy + 1), (cx - 1, cy - 1)]:
        rows[fy] |= (1 << fx)
    board = tuple(rows)

    # Act
    status = tspin_status(board, rot, px, py, kick_index=0)

    # Assert: both front (bottom) corners filled => full T-spin
    assert status == "full"


def test_tspin_none_when_too_few_corners():
    # Arrange: only one corner filled
    px, py, rot = 3, 36, 2
    cx, cy = px + 1, py + 1
    rows = [0] * HEIGHT
    rows[cy + 1] |= (1 << (cx - 1))
    board = tuple(rows)

    # Act / Assert
    assert tspin_status(board, rot, px, py, kick_index=0) == "none"


def test_board_features_counts_a_hole():
    # Arrange: one filled cell with a gap beneath it -> exactly one hole
    rows = [0] * HEIGHT
    rows[HEIGHT - 2] |= 1          # column 0 filled one above the floor
    board = tuple(rows)            # floor (HEIGHT-1) under it is empty -> hole

    # Act
    f = board_features(board)

    # Assert
    assert f["holes"] == 1
    assert f["heights"][0] == 2


def test_best_move_returns_legal_plan_on_empty_board():
    # Arrange
    game = Game(seed=1)

    # Act
    plan = best_move(game.board, game.queue, game.hold, weights=ATTACK,
                     width=8, depth=2)

    # Assert
    assert plan is not None
    use_hold, placement = plan
    assert placement.piece in PIECES
    new_board, lines, pc = lock_placement(game.board, placement)
    assert 0 <= lines <= 4


def test_ai_clears_lines_over_a_short_game():
    # Arrange
    game = Game(seed=42)

    # Act: play 40 pieces with a small, fast search
    for _ in range(40):
        plan = best_move(game.board, game.queue, game.hold, game.b2b,
                         game.combo, ATTACK, width=12, depth=3)
        assert plan is not None
        game.step(plan)
        if game.over:
            break

    # Assert: a competent AI clears plenty of lines and survives 40 pieces
    assert not game.over
    assert game.lines >= 8


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
