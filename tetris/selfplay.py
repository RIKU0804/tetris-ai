"""Shared self-play helpers used by the benchmark and the genetic tuner."""

from .game import Game
from .ai import best_move

TOPOUT_PENALTY = 8.0
LINE_WEIGHT = 0.3


def play_game(seed, max_pieces, weights, width, depth, preview=5):
    """Play one solo game and return the finished Game state."""
    game = Game(seed=seed, preview=preview)
    while not game.over and game.pieces < max_pieces:
        plan = best_move(game.board, game.queue, game.hold,
                         game.b2b, game.combo, weights, width, depth)
        if plan is None:
            break
        game.step(plan)
    return game


def game_score(game, max_pieces):
    """Fitness of a single game: reward attack (the VS metric) plus a little
    line clearing, and punish topping out before the piece cap."""
    score = game.attack + LINE_WEIGHT * game.lines
    if game.over and game.pieces < max_pieces:
        score -= TOPOUT_PENALTY
    return score


def evaluate_weights(weights, seeds, max_pieces, width, depth, preview=5):
    """Mean game_score over several seeds. This is the tuner's objective."""
    total = 0.0
    for s in seeds:
        game = play_game(s, max_pieces, weights, width, depth, preview)
        total += game_score(game, max_pieces)
    return total / len(seeds)
