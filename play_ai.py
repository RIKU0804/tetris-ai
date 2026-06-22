"""Watch the AI play (requires pygame).

    pip install pygame
    python play_ai.py
    python play_ai.py --preset attack --fps 8 --width 48 --depth 5

Controls:
    space ........ pause / resume
    up / down .... AI moves faster / slower
    right or n ... single step (when paused)
    r ............ restart
    q or esc ..... quit
"""

import argparse
import time

from tetris.constants import WIDTH, HEIGHT
from tetris.game import Game
from tetris.ai import best_move
from tetris.evaluate import get_weights


def fresh_colorgrid():
    return [[None] * WIDTH for _ in range(HEIGHT)]


def apply_colorgrid(colorgrid, cells, piece):
    """Mirror board.clear_lines on the parallel color grid so the rendered stack
    stays in sync with the engine board."""
    for (x, y) in cells:
        colorgrid[y][x] = piece
    kept = [row for row in colorgrid if any(c is None for c in row)]
    cleared = HEIGHT - len(kept)
    if cleared:
        colorgrid[:] = [[None] * WIDTH for _ in range(cleared)] + kept


def main():
    ap = argparse.ArgumentParser(description="Watch the Tetris AI play.")
    ap.add_argument("--preset", default="attack", choices=["attack", "survival"])
    ap.add_argument("--width", type=int, default=40, help="beam width")
    ap.add_argument("--depth", type=int, default=5, help="lookahead depth")
    ap.add_argument("--preview", type=int, default=5)
    ap.add_argument("--fps", type=float, default=6.0, help="AI moves per second")
    ap.add_argument("--cell", type=int, default=30, help="cell size in pixels")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    try:
        from tetris.render import Renderer
    except ImportError:
        raise SystemExit(
            "pygame is required for the visualizer. Install it with:\n"
            "    pip install pygame\n"
            "or run the headless benchmark instead:\n"
            "    python benchmark.py"
        )

    weights = get_weights(args.preset)
    renderer = Renderer(cell=args.cell, preview=args.preview)

    def new_game(seed):
        return Game(seed=seed, preview=args.preview), fresh_colorgrid(), None

    seed = args.seed
    game, colorgrid, last_cells = new_game(seed)
    move_interval = 1.0 / max(args.fps, 0.5)
    fps = args.fps
    paused = False
    last_move = 0.0
    smoothed_pps = 0.0
    running = True

    while running:
        ctrl = renderer.poll()
        if ctrl["quit"]:
            running = False
        if ctrl["toggle_pause"]:
            paused = not paused
        if ctrl["faster"]:
            fps = min(60.0, fps * 1.4)
            move_interval = 1.0 / fps
        if ctrl["slower"]:
            fps = max(0.5, fps / 1.4)
            move_interval = 1.0 / fps
        if ctrl["restart"]:
            if seed is not None:
                seed += 1
            game, colorgrid, last_cells = new_game(seed)
            last_move = 0.0

        now = time.perf_counter()
        do_step = (not game.over) and (
            (not paused and now - last_move >= move_interval) or ctrl["step"]
        )
        if do_step:
            t0 = time.perf_counter()
            plan = best_move(game.board, game.queue, game.hold, game.b2b,
                             game.combo, weights, args.width, args.depth)
            dt = time.perf_counter() - t0
            if plan is None:
                game.over = True
            else:
                _, placement = plan
                game.step(plan)
                last_cells = placement.cells
                apply_colorgrid(colorgrid, placement.cells, placement.piece)
                inst_pps = 1.0 / dt if dt > 0 else 0.0
                smoothed_pps = inst_pps if smoothed_pps == 0 else 0.8 * smoothed_pps + 0.2 * inst_pps
            last_move = now

        renderer.draw(game, colorgrid, last_cells, fps, paused,
                      {"pps": smoothed_pps})
        renderer.tick(60)

    renderer.quit()


if __name__ == "__main__":
    main()
