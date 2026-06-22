"""Game state for AI self-play: board, hold, next queue, and real scoring stats.

The AI hard-drops every piece (no gravity/lock-delay simulation needed), so this
class focuses on faithfully tracking line clears, T-spins, back-to-back, combo,
attack ("garbage" sent) and score the way a guideline game would.
"""

from .constants import SPAWN_X, SPAWN_Y
from .board import EMPTY_BOARD, collides
from .srs import cells_at
from .moves import lock_placement
from .randomizer import SevenBag

# Attack (garbage lines sent) per clear type, indexed by lines cleared.
_ATTACK_NONE = (0, 0, 1, 2, 4)
_ATTACK_TSPIN = (0, 2, 4, 6)
_ATTACK_MINI = (0, 1, 2)
# Combo attack bonus, indexed by combo count.
_COMBO = (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5)
_B2B_BONUS = 1
_PC_BONUS = 10

# Score per clear (pre back-to-back multiplier).
_SCORE = {
    ("none", 1): 100, ("none", 2): 300, ("none", 3): 500, ("none", 4): 800,
    ("mini", 0): 100, ("mini", 1): 200, ("mini", 2): 400,
    ("full", 0): 400, ("full", 1): 800, ("full", 2): 1200, ("full", 3): 1600,
}
_PC_SCORE = 3000


class Game:
    def __init__(self, seed=None, preview=5):
        self.bag = SevenBag(seed)
        self.preview = preview
        self.board = EMPTY_BOARD
        self.hold = None
        self.queue = [self.bag.next() for _ in range(preview + 1)]
        self.b2b = 0
        self.combo = 0
        # cumulative stats
        self.lines = 0
        self.pieces = 0
        self.score = 0
        self.attack = 0
        self.tetrises = 0
        self.tspins = 0
        self.perfect_clears = 0
        self.max_b2b = 0
        self.over = False
        # last move info (for rendering)
        self.last_cleared = 0
        self.last_spin = "none"
        self.last_attack = 0

    def active(self):
        return self.queue[0]

    def next_pieces(self, n):
        return self.queue[1:1 + n]

    def _refill(self):
        while len(self.queue) < self.preview + 1:
            self.queue.append(self.bag.next())

    def do_hold(self):
        if self.hold is None:
            self.hold = self.queue.pop(0)
            self._refill()
        else:
            self.hold, self.queue[0] = self.queue[0], self.hold

    def spawn_ok(self):
        """True if the active piece can spawn on the current board."""
        return not collides(self.board, cells_at(self.active(), 0, SPAWN_X, SPAWN_Y))

    def step(self, plan):
        """Apply (use_hold, placement). Updates board and all stats."""
        if self.over:
            return
        use_hold, pl = plan
        if use_hold:
            self.do_hold()
        active = self.queue[0]
        if pl.piece != active:
            raise ValueError(f"plan piece {pl.piece} != active {active}")

        new_board, lines, pc = lock_placement(self.board, pl)
        self.board = new_board
        self.pieces += 1
        self.lines += lines
        self._apply_clear(lines, pl.spin, pc)

        self.queue.pop(0)
        self._refill()
        if not self.spawn_ok():
            self.over = True

    def _apply_clear(self, lines, spin, pc):
        self.last_cleared = lines
        self.last_spin = spin
        difficult = (lines == 4) or (spin in ("full", "mini") and lines > 0)

        if spin in ("full", "mini") and (lines > 0 or spin == "full"):
            self.tspins += 1 if lines > 0 else 0
        if lines == 4:
            self.tetrises += 1

        attack = 0
        if lines > 0:
            self.combo += 1
            if spin == "full":
                attack += _ATTACK_TSPIN[min(lines, 3)]
            elif spin == "mini":
                attack += _ATTACK_MINI[min(lines, 2)]
            else:
                attack += _ATTACK_NONE[min(lines, 4)]
            if difficult and self.b2b > 0:
                attack += _B2B_BONUS
            attack += _COMBO[min(self.combo, len(_COMBO) - 1)]
            if pc:
                attack += _PC_BONUS
                self.perfect_clears += 1
            # back-to-back update
            self.b2b = self.b2b + 1 if difficult else 0
            self.max_b2b = max(self.max_b2b, self.b2b)
        else:
            self.combo = 0
            # no clear: b2b chain is preserved

        self.attack += attack
        self.last_attack = attack
        self._add_score(lines, spin, pc, difficult)

    def _add_score(self, lines, spin, pc, difficult):
        if lines == 0 and spin == "none":
            return
        base = _SCORE.get((spin, lines), 0)
        if difficult and self.b2b > 1:
            base = int(base * 1.5)
        if pc:
            base += _PC_SCORE
        self.score += base
