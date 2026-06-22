"""A strong, self-contained Tetris AI (SRS engine + beam search)."""

from .game import Game
from .ai import best_move
from .evaluate import get_weights, ATTACK, SURVIVAL

__all__ = ["Game", "best_move", "get_weights", "ATTACK", "SURVIVAL"]
