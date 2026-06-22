"""Beam-search Tetris AI.

For each move the AI looks several pieces ahead (using the known next queue and
the hold piece), keeping only the best `width` board states at every ply. The
value of a leaf is the sum of the immediate rewards collected along the path
plus the positional score of its final board. The first action of the best leaf
is played; the search is re-run after every placement (receding horizon).

This combination — full reachable-placement generation (so spins/tucks are on
the table) + a strong positional evaluation + multi-piece lookahead — is what
makes the bot play far beyond human level.
"""

from .moves import generate_placements, lock_placement
from .evaluate import positional_score, line_reward, ATTACK

DEATH = -1e9


class _Node:
    __slots__ = ("board", "queue", "hold", "b2b", "combo", "first", "reward", "rank")

    def __init__(self, board, queue, hold, b2b, combo, first, reward, rank):
        self.board = board
        self.queue = queue
        self.hold = hold
        self.b2b = b2b
        self.combo = combo
        self.first = first      # (use_hold, Placement) chosen at the root ply
        self.reward = reward    # cumulative immediate reward along the path
        self.rank = rank        # reward + positional_score(board)


def _hold_options(queue, hold):
    """Yield (use_hold, piece_to_place, remaining_queue, new_hold) tuples.

    Encodes standard hold semantics: holding swaps the active piece with the
    hold slot (or pulls the next piece if the slot is empty).
    """
    if not queue:
        return
    # Play the active piece as-is.
    yield (False, queue[0], queue[1:], hold)
    # Use hold.
    if hold is None:
        if len(queue) >= 2:
            yield (True, queue[1], queue[2:], queue[0])
    else:
        yield (True, hold, queue[1:], queue[0])


def _expand(node, w, cache):
    """Expand one ply. Returns a list of child nodes, [] if topped out, or None
    if there is no known piece left to place (a natural leaf). `cache` memoizes
    the positional score per board across the whole search."""
    if not node.queue:
        return None
    children = []
    for use_hold, piece, remaining, new_hold in _hold_options(node.queue, node.hold):
        for pl in generate_placements(node.board, piece):
            new_board, lines, pc = lock_placement(node.board, pl)
            imm, nb2b, ncombo = line_reward(lines, pl.spin, pc, node.b2b, node.combo, w)
            reward = node.reward + imm
            first = node.first if node.first is not None else (use_hold, pl)
            ps = cache.get(new_board)
            if ps is None:
                ps = positional_score(new_board, w)
                cache[new_board] = ps
            children.append(_Node(new_board, remaining, new_hold, nb2b, ncombo,
                                  first, reward, reward + ps))
    return children


def best_move(board, queue, hold=None, b2b=0, combo=0,
              weights=ATTACK, width=64, depth=5):
    """Return (use_hold, Placement) for the active piece, or None if no legal
    placement exists (the game is over).

    queue[0] is the active piece; the rest is the visible preview.
    """
    if not queue:
        return None

    root = _Node(board, tuple(queue), hold, b2b, combo, None, 0.0,
                 positional_score(board, weights))
    beam = [root]
    cache = {}  # board -> positional score, reused across all plies

    for _ in range(max(1, depth)):
        nxt = []
        expanded = False
        for node in beam:
            children = _expand(node, weights, cache)
            if children is None:        # ran out of known pieces -> keep as leaf
                nxt.append(node)
            elif not children:          # topped out -> dead leaf, avoid this path
                node.rank = DEATH
                nxt.append(node)
            else:
                expanded = True
                nxt.extend(children)

        if not nxt:
            break

        # Transposition pruning: keep the best node per (board, hold) signature.
        best_by_sig = {}
        for node in nxt:
            sig = (node.board, node.hold)
            cur = best_by_sig.get(sig)
            if cur is None or node.rank > cur.rank:
                best_by_sig[sig] = node
        pruned = list(best_by_sig.values())

        pruned.sort(key=lambda n: n.rank, reverse=True)
        beam = pruned[:width]
        if not expanded:
            break

    best = max(beam, key=lambda n: n.rank)
    return best.first
