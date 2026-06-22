//! Evaluation: weights (JSON-compatible with the Python `tuned.json`),
//! positional score, and immediate line/spin reward.

use crate::engine::{Features, Spin};

/// Field names in the same order as `as_vec`/`from_vec`, used for JSON I/O.
pub const WEIGHT_NAMES: [&str; 20] = [
    "holes", "hole_depth", "agg_height", "max_height", "bumpiness",
    "row_transitions", "column_transitions", "well_secondary", "tetris_ready",
    "clear1", "clear2", "clear3", "clear4", "tspin_mini", "tspin1", "tspin2",
    "tspin3", "b2b", "combo", "perfect_clear",
];

#[derive(Clone, Copy, Default)]
pub struct Weights {
    pub holes: f64,
    pub hole_depth: f64,
    pub agg_height: f64,
    pub max_height: f64,
    pub bumpiness: f64,
    pub row_transitions: f64,
    pub column_transitions: f64,
    pub well_secondary: f64,
    pub tetris_ready: f64,
    pub clear1: f64,
    pub clear2: f64,
    pub clear3: f64,
    pub clear4: f64,
    pub tspin_mini: f64,
    pub tspin1: f64,
    pub tspin2: f64,
    pub tspin3: f64,
    pub b2b: f64,
    pub combo: f64,
    pub perfect_clear: f64,
}

impl Weights {
    pub fn as_vec(&self) -> Vec<f64> {
        vec![
            self.holes, self.hole_depth, self.agg_height, self.max_height,
            self.bumpiness, self.row_transitions, self.column_transitions,
            self.well_secondary, self.tetris_ready, self.clear1, self.clear2,
            self.clear3, self.clear4, self.tspin_mini, self.tspin1, self.tspin2,
            self.tspin3, self.b2b, self.combo, self.perfect_clear,
        ]
    }

    pub fn from_vec(v: &[f64]) -> Weights {
        Weights {
            holes: v[0], hole_depth: v[1], agg_height: v[2], max_height: v[3],
            bumpiness: v[4], row_transitions: v[5], column_transitions: v[6],
            well_secondary: v[7], tetris_ready: v[8], clear1: v[9], clear2: v[10],
            clear3: v[11], clear4: v[12], tspin_mini: v[13], tspin1: v[14],
            tspin2: v[15], tspin3: v[16], b2b: v[17], combo: v[18], perfect_clear: v[19],
        }
    }

    pub const LEN: usize = 20;
}

pub fn attack_preset() -> Weights {
    Weights {
        holes: -4.0,
        hole_depth: -0.55,
        agg_height: -0.15,
        max_height: -0.85,
        bumpiness: -0.28,
        row_transitions: -0.20,
        column_transitions: -0.45,
        well_secondary: -0.6,
        tetris_ready: 2.0,
        clear1: -2.2,
        clear2: -1.0,
        clear3: -0.5,
        clear4: 8.0,
        tspin_mini: 0.5,
        tspin1: 4.0,
        tspin2: 12.0,
        tspin3: 18.0,
        b2b: 3.0,
        combo: 0.8,
        perfect_clear: 24.0,
    }
}

// Rough per-feature scales so MLP inputs are ~O(1) (order matches the 9
// positional features below).
const NORM: [f64; 9] = [16.0, 40.0, 120.0, 20.0, 40.0, 40.0, 40.0, 30.0, 4.0];

/// Evaluation model: `positional = linear(features) + residual MLP(features)`.
/// Parameter layout: [9 linear] ++ [W1 (H*9)] ++ [b1 (H)] ++ [W2 (H)] ++
/// [11 line-reward weights]. With `hidden == 0` this is exactly the original
/// 20-weight linear model, so existing tuned files load unchanged.
pub struct Model {
    pub params: Vec<f64>,
    pub hidden: usize,
}

impl Model {
    pub fn param_len(hidden: usize) -> usize {
        20 + hidden * 11
    }

    pub fn from_params(params: Vec<f64>, hidden: usize) -> Model {
        Model { params, hidden }
    }

    pub fn linear(w: &Weights) -> Model {
        Model { params: w.as_vec(), hidden: 0 }
    }

    /// Warm-start an MLP from a linear champion: identical linear weights and
    /// line rewards, MLP residual zeroed so it starts == the champion.
    pub fn warmstart(w: &Weights, hidden: usize) -> Vec<f64> {
        let lin = w.as_vec();
        let mut v = Vec::with_capacity(Self::param_len(hidden));
        v.extend_from_slice(&lin[0..9]); // linear positional
        v.extend(std::iter::repeat(0.0).take(hidden * 11)); // W1, b1, W2 = 0
        v.extend_from_slice(&lin[9..20]); // line rewards
        v
    }

    #[inline]
    pub fn positional(&self, f: &Features) -> f64 {
        let p = &self.params;
        let feats = [
            f.holes as f64,
            f.hole_depth as f64,
            f.agg_height as f64,
            f.max_height as f64,
            f.bumpiness as f64,
            f.row_transitions as f64,
            f.column_transitions as f64,
            f.well_secondary as f64,
            f.tetris_ready as f64,
        ];
        let mut score = 0.0;
        for i in 0..9 {
            score += p[i] * feats[i];
        }
        let h = self.hidden;
        if h > 0 {
            let w1 = 9;
            let b1 = 9 + h * 9;
            let w2 = 9 + h * 9 + h;
            for j in 0..h {
                let mut a = p[b1 + j];
                let base = w1 + j * 9;
                for i in 0..9 {
                    a += p[base + i] * (feats[i] / NORM[i]);
                }
                score += p[w2 + j] * a.tanh();
            }
        }
        score
    }

    /// Immediate reward for a placement plus updated (b2b, combo) counters.
    /// The 11 line-reward weights are the last 11 params.
    #[inline]
    pub fn line_reward(
        &self,
        lines: usize,
        spin: Spin,
        pc: bool,
        b2b_before: i32,
        combo_before: i32,
    ) -> (f64, i32, i32) {
        let r = &self.params[self.params.len() - 11..];
        // r = clear1,clear2,clear3,clear4,tspin_mini,tspin1,tspin2,tspin3,b2b,combo,perfect_clear
        let (base, difficult) = match spin {
            Spin::Full => {
                let b = match lines {
                    0 => 0.0,
                    1 => r[5],
                    2 => r[6],
                    _ => r[7],
                };
                (b, lines > 0)
            }
            Spin::Mini => (if lines > 0 { r[4] } else { 0.0 }, lines > 0),
            Spin::None => {
                let b = match lines {
                    0 => 0.0,
                    1 => r[0],
                    2 => r[1],
                    3 => r[2],
                    _ => r[3],
                };
                (b, lines == 4)
            }
        };

        let mut reward = base;
        let (new_b2b, new_combo);
        if lines == 0 {
            new_b2b = b2b_before;
            new_combo = 0;
        } else {
            new_combo = combo_before + 1;
            if difficult {
                if b2b_before > 0 {
                    reward += r[8];
                }
                new_b2b = b2b_before + 1;
            } else {
                new_b2b = 0;
            }
            if new_combo > 1 {
                reward += r[9] * (new_combo - 1) as f64;
            }
        }
        if pc {
            reward += r[10];
        }
        (reward, new_b2b, new_combo)
    }
}
