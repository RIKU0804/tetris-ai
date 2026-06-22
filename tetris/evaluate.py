"""Evaluation function: turn a board + the move that produced it into a score.

Higher is better. The score has two parts:
  * a positional term computed from the resulting board (penalising holes,
    height, bumpiness, transitions and secondary wells), and
  * an immediate reward for the line clear / spin that the move performed,
    including back-to-back and combo bonuses.

Two presets are provided. "attack" keeps a single Tetris well and strongly
favours Tetrises and T-spins (good for versus play); "survival" clears more
greedily to last as long as possible (good for marathon / endurance).
"""

import json
from dataclasses import dataclass, fields

from .board import board_features


@dataclass(frozen=True)
class Weights:
    # Positional penalties (multiplied by board features; negative = penalty).
    holes: float
    hole_depth: float
    agg_height: float
    max_height: float
    bumpiness: float
    row_transitions: float
    column_transitions: float
    well_secondary: float
    tetris_ready: float  # reward (positive): rows set up for a clean clear
    # Immediate line / spin rewards.
    clear1: float
    clear2: float
    clear3: float
    clear4: float
    tspin_mini: float
    tspin1: float
    tspin2: float
    tspin3: float
    b2b: float
    combo: float
    perfect_clear: float


ATTACK = Weights(
    holes=-4.0,
    hole_depth=-0.55,
    agg_height=-0.15,
    max_height=-0.85,
    bumpiness=-0.28,
    row_transitions=-0.20,
    column_transitions=-0.45,
    well_secondary=-0.6,
    tetris_ready=2.0,
    clear1=-2.2,
    clear2=-1.0,
    clear3=-0.5,
    clear4=8.0,
    tspin_mini=0.5,
    tspin1=4.0,
    tspin2=12.0,
    tspin3=18.0,
    b2b=3.0,
    combo=0.8,
    perfect_clear=24.0,
)

SURVIVAL = Weights(
    holes=-5.5,
    hole_depth=-0.7,
    agg_height=-0.35,
    max_height=-1.2,
    bumpiness=-0.35,
    row_transitions=-0.30,
    column_transitions=-0.65,
    well_secondary=-0.5,
    tetris_ready=1.2,
    clear1=0.5,
    clear2=1.2,
    clear3=2.5,
    clear4=6.0,
    tspin_mini=0.3,
    tspin1=2.0,
    tspin2=6.0,
    tspin3=10.0,
    b2b=1.0,
    combo=0.5,
    perfect_clear=18.0,
)

PRESETS = {"attack": ATTACK, "survival": SURVIVAL}


def get_weights(name):
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown preset '{name}', choose from {list(PRESETS)}")


# --- (de)serialization, used by the genetic tuner and --weights flags --------

WEIGHT_FIELDS = tuple(f.name for f in fields(Weights))


def to_vector(w):
    """Weights -> list[float] in a fixed field order."""
    return [getattr(w, n) for n in WEIGHT_FIELDS]


def from_vector(vec):
    """list[float] -> Weights (fixed field order)."""
    return Weights(**{n: float(v) for n, v in zip(WEIGHT_FIELDS, vec)})


def to_dict(w):
    return {n: getattr(w, n) for n in WEIGHT_FIELDS}


def save_weights(w, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_dict(w), f, indent=2)


def load_weights(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Missing fields default to 0.0 so weights saved under an older feature set
    # still load (new features are simply ignored until re-tuned).
    return Weights(**{n: float(data.get(n, 0.0)) for n in WEIGHT_FIELDS})


def positional_score(board, w):
    """Board-only score (negative; less bad = higher)."""
    f = board_features(board)
    return (
        w.holes * f["holes"]
        + w.hole_depth * f["hole_depth"]
        + w.agg_height * f["agg_height"]
        + w.max_height * f["max_height"]
        + w.bumpiness * f["bumpiness"]
        + w.row_transitions * f["row_transitions"]
        + w.column_transitions * f["column_transitions"]
        + w.well_secondary * f["well_secondary"]
        + w.tetris_ready * f["tetris_ready"]
    )


def line_reward(lines, spin, perfect_clear, b2b_before, combo_before, w):
    """Immediate reward for a placement plus the updated (b2b, combo) counters.

    Returns (reward, new_b2b, new_combo).
    A "difficult" clear (Tetris or any line-clearing T-spin) extends back-to-back.
    """
    difficult = False
    if spin == "full":
        base = (0.0, w.tspin1, w.tspin2, w.tspin3)[lines] if lines <= 3 else w.tspin3
        difficult = lines > 0
    elif spin == "mini":
        base = w.tspin_mini if lines > 0 else 0.0
        difficult = lines > 0
    else:
        base = (0.0, w.clear1, w.clear2, w.clear3, w.clear4)[lines] if lines <= 4 else w.clear4
        difficult = lines == 4

    reward = base

    if lines == 0:
        new_b2b = b2b_before          # no clear: chain preserved, combo resets
        new_combo = 0
    else:
        new_combo = combo_before + 1
        if difficult:
            if b2b_before > 0:
                reward += w.b2b
            new_b2b = b2b_before + 1
        else:
            new_b2b = 0
        if new_combo > 1:
            reward += w.combo * (new_combo - 1)

    if perfect_clear:
        reward += w.perfect_clear

    return reward, new_b2b, new_combo
