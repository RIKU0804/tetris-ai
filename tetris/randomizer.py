"""7-bag randomizer (guideline piece distribution)."""

import random

from .constants import PIECES


class SevenBag:
    """Yields pieces in shuffled bags of all seven tetrominoes."""

    def __init__(self, seed=None):
        self._rng = random.Random(seed)
        self._bag = []

    def next(self):
        if not self._bag:
            self._bag = list(PIECES)
            self._rng.shuffle(self._bag)
        return self._bag.pop()
