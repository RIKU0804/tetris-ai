"""Headless benchmark: let the AI play and report how strong it is.

Pure standard library (no pygame needed).

Examples:
    python benchmark.py                       # 1 game, 500 pieces, attack preset
    python benchmark.py --games 5 --pieces 300
    python benchmark.py --preset survival --width 96 --depth 6
"""

import argparse
import time

from tetris.selfplay import play_game
from tetris.evaluate import get_weights, load_weights


def main():
    ap = argparse.ArgumentParser(description="Benchmark the Tetris AI.")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--pieces", type=int, default=500, help="piece cap per game")
    ap.add_argument("--width", type=int, default=64, help="beam width")
    ap.add_argument("--depth", type=int, default=5, help="lookahead depth (plies)")
    ap.add_argument("--preset", default="attack", choices=["attack", "survival"])
    ap.add_argument("--weights", default=None,
                    help="path to a tuned weights JSON (overrides --preset)")
    ap.add_argument("--preview", type=int, default=5, help="visible next pieces")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.weights:
        weights = load_weights(args.weights)
        weights_label = args.weights
    else:
        weights = get_weights(args.preset)
        weights_label = args.preset
    totals = {
        "pieces": 0, "lines": 0, "tetrises": 0, "tspins": 0,
        "attack": 0, "pc": 0, "score": 0, "topped": 0,
    }
    start = time.perf_counter()

    for g in range(args.games):
        seed = None if args.seed is None else args.seed + g
        game = play_game(seed, args.pieces, weights, args.width, args.depth, args.preview)
        totals["pieces"] += game.pieces
        totals["lines"] += game.lines
        totals["tetrises"] += game.tetrises
        totals["tspins"] += game.tspins
        totals["attack"] += game.attack
        totals["pc"] += game.perfect_clears
        totals["score"] += game.score
        totals["topped"] += 1 if game.over else 0
        if not args.quiet:
            status = "TOPPED OUT" if game.over else "survived"
            print(
                f"game {g + 1:>2}: {game.pieces:>4} pieces | {game.lines:>4} lines | "
                f"{game.tetrises:>3} tetris | {game.tspins:>3} t-spin | "
                f"{game.attack:>4} atk | {game.perfect_clears} PC | {status}"
            )

    elapsed = time.perf_counter() - start
    pieces = max(totals["pieces"], 1)
    lines = max(totals["lines"], 1)
    pps = totals["pieces"] / elapsed if elapsed else 0.0

    print("-" * 64)
    print(f"weights={weights_label} width={args.width} depth={args.depth} games={args.games}")
    print(f"total: {totals['pieces']} pieces, {totals['lines']} lines, "
          f"{totals['tetrises']} tetrises, {totals['tspins']} t-spins, "
          f"{totals['pc']} perfect clears")
    print(f"top-out games: {totals['topped']}/{args.games}")
    # Max possible is 0.4 lines/piece (4 cells / 10 cells-per-line).
    lpp = totals["lines"] / pieces
    print(f"lines/piece: {lpp:.3f}  (efficiency {100 * lpp / 0.4:.1f}% of theoretical max)")
    print(f"tetris share of clears: {100 * 4 * totals['tetrises'] / lines:.1f}%")
    print(f"attack/piece (APP): {totals['attack'] / pieces:.3f}")
    print(f"speed: {pps:.1f} pieces/sec ({elapsed:.1f}s for {totals['pieces']} pieces)")


if __name__ == "__main__":
    main()
