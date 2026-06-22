//! Versus environment: two AIs play simultaneously, line clears send garbage to
//! the opponent (with offset/cancel and a per-turn cap), and the fitness for the
//! GA is match performance — so weights are optimized to *win battles*, not just
//! maximize solo attack.

use std::collections::HashMap;

use crate::engine::{collides, HEIGHT, SPAWN_X, SPAWN_Y, WIDTH};
use crate::eval::{attack_preset, Model};
use crate::{best_move, build_base, geti, getf, load_model, model_linear_weights, run_ga, Game, Rng};

const MAX_GARBAGE_PER_TURN: i32 = 8;

pub struct VsResult {
    pub winner: u8, // 0 = P0, 1 = P1, 2 = draw
    pub attack: [i32; 2],
    pub pieces: i32,
}

/// Play one VS match. Both players receive the same piece sequence (fair), but
/// garbage hole columns are drawn from a separate RNG.
pub fn play_vs(
    seed: u64,
    max_pieces: i32,
    m0: &Model,
    m1: &Model,
    width: usize,
    depth: usize,
    preview: usize,
    gseed: u64,
) -> VsResult {
    let mut games = [Game::new(seed, preview), Game::new(seed, preview)];
    let m = [m0, m1];
    let mut pending = [0i32, 0i32];
    let mut grng = Rng::new(gseed);
    let mut pieces = 0i32;

    while pieces < max_pieces && !games[0].over && !games[1].over {
        let mut incoming = [0i32, 0i32];
        for p in 0..2 {
            if games[p].over {
                continue;
            }
            let plan = best_move(
                &games[p].board, &games[p].queue, games[p].hold,
                games[p].b2b, games[p].combo, m[p], width, depth,
            );
            match plan {
                None => games[p].over = true,
                Some((uh, pl)) => {
                    let atk = games[p].step(uh, &pl);
                    let lines = games[p].last_cleared;
                    // outgoing attack first cancels our own pending garbage
                    let cancel = atk.min(pending[p]);
                    pending[p] -= cancel;
                    incoming[1 - p] += atk - cancel;
                    // if we didn't clear a line, tank some pending garbage now
                    if lines == 0 && pending[p] > 0 {
                        let dump = pending[p].min(MAX_GARBAGE_PER_TURN);
                        let hole = grng.range(WIDTH);
                        games[p].add_garbage(dump as usize, hole);
                        pending[p] -= dump;
                        if collides(&games[p].board, games[p].queue[0], 0, SPAWN_X, SPAWN_Y) {
                            games[p].over = true;
                        }
                    }
                }
            }
        }
        // garbage has a one-turn delay before it can be cancelled / tanked
        pending[0] += incoming[0];
        pending[1] += incoming[1];
        pieces += 1;
    }

    let attack = [games[0].attack, games[1].attack];
    let winner = if games[0].over && !games[1].over {
        1
    } else if games[1].over && !games[0].over {
        0
    } else if attack[0] > attack[1] {
        0
    } else if attack[1] > attack[0] {
        1
    } else {
        2
    };
    VsResult { winner, attack, pieces }
}

fn match_score(cand_side: usize, r: &VsResult) -> f64 {
    let opp = 1 - cand_side;
    let diff = (r.attack[cand_side] - r.attack[opp]) as f64;
    let win = if r.winner as usize == cand_side {
        1.0
    } else if r.winner as usize == opp {
        -1.0
    } else {
        0.0
    };
    diff + 50.0 * win // smooth attack差 + 大きめの勝敗ボーナス
}

/// Fitness = candidate's VS performance against a fixed champion, playing both
/// sides on each seed to remove side bias.
pub fn vs_fitness(
    cand: &[f64],
    champ: &Model,
    seeds: &[u64],
    max_pieces: i32,
    width: usize,
    depth: usize,
    preview: usize,
    hidden: usize,
) -> f64 {
    let cw = Model::from_params(cand.to_vec(), hidden);
    let mut score = 0.0;
    for &s in seeds {
        let g = s.wrapping_add(777);
        let r0 = play_vs(s, max_pieces, &cw, champ, width, depth, preview, g);
        score += match_score(0, &r0);
        let r1 = play_vs(s, max_pieces, champ, &cw, width, depth, preview, g);
        score += match_score(1, &r1);
    }
    score / (seeds.len() as f64 * 2.0)
}

pub fn cmd_vs(m: &HashMap<String, String>) {
    let games = geti(m, "games", 5);
    let pieces = geti(m, "pieces", 600) as i32;
    let width = geti(m, "width", 24) as usize;
    let depth = geti(m, "depth", 6) as usize;
    let preview = geti(m, "preview", 6) as usize;
    let seed = geti(m, "seed", 0) as u64;
    let p0 = m.get("p0").map(|p| load_model(p)).unwrap_or_else(|| Model::linear(&attack_preset()));
    let p1 = m.get("p1").map(|p| load_model(p)).unwrap_or_else(|| Model::linear(&attack_preset()));
    let l0 = m.get("p0").cloned().unwrap_or_else(|| "attack".into());
    let l1 = m.get("p1").cloned().unwrap_or_else(|| "attack".into());

    let mut wins = [0i32, 0i32, 0i32];
    for g in 0..games {
        let r = play_vs(
            seed + g as u64, pieces, &p0, &p1, width, depth, preview, seed + g as u64 + 777,
        );
        wins[r.winner as usize] += 1;
        let w = match r.winner {
            0 => "P0",
            1 => "P1",
            _ => "draw",
        };
        println!(
            "match {:>2}: P0 atk {:>4} | P1 atk {:>4} | {} pieces | winner: {}",
            g + 1, r.attack[0], r.attack[1], r.pieces, w
        );
    }
    println!("{}", "-".repeat(56));
    println!("P0={} P1={} width={} depth={} preview={}", l0, l1, width, depth, preview);
    println!(
        "results: P0 {} wins, P1 {} wins, {} draws (of {})",
        wins[0], wins[1], wins[2], games
    );
}

pub fn cmd_vs_tune(m: &HashMap<String, String>) {
    let pop_size = geti(m, "pop", 24) as usize;
    let gens = geti(m, "gens", 30) as usize;
    let games = geti(m, "games", 6) as usize;
    let pieces = geti(m, "pieces", 500) as i32;
    let width = geti(m, "width", 20) as usize;
    let depth = geti(m, "depth", 6) as usize;
    let preview = geti(m, "preview", 6) as usize;
    let elite = geti(m, "elite", 3) as usize;
    let mrate = getf(m, "mutate", 0.2);
    let mscale = getf(m, "scale", 0.2);
    let hidden = geti(m, "hidden", 0) as usize;
    let seed = geti(m, "seed", 1) as u64;
    let out = m.get("out").cloned().unwrap_or_else(|| "tuned_vs.json".into());
    let opp_path = m.get("opponent").cloned().unwrap_or_else(|| "tuned_rs.json".into());

    let champ = load_model(&opp_path);
    let base = if m.get("init").is_some() {
        build_base(m, hidden)
    } else if champ.hidden == hidden {
        champ.params.clone() // warm-start from the opponent
    } else {
        let lw = model_linear_weights(&champ);
        if hidden == 0 {
            lw.as_vec()
        } else {
            Model::warmstart(&lw, hidden)
        }
    };
    let seeds: Vec<u64> = (0..games as u64).map(|i| seed + i).collect();

    println!(
        "VS-tune vs opponent={} | pieces={} width={} depth={} preview={} hidden={} seeds={}",
        opp_path, pieces, width, depth, preview, hidden, games
    );
    let fitness =
        |ind: &[f64]| vs_fitness(ind, &champ, &seeds, pieces, width, depth, preview, hidden);
    run_ga(base, pop_size, gens, elite, mrate, mscale, seed, &out, hidden, &fitness);
}

fn rows_json(board: &crate::engine::Board) -> String {
    let mut s = String::from("[");
    for (k, y) in ((HEIGHT - 20)..HEIGHT).enumerate() {
        if k > 0 {
            s.push(',');
        }
        s.push_str(&board[y].to_string()); // 10-bit bitmask per visible row
    }
    s.push(']');
    s
}

/// Play one match and write a JSON replay (both boards per turn) for a viewer.
pub fn cmd_vs_replay(m: &HashMap<String, String>) {
    let pieces = geti(m, "pieces", 120) as i32;
    let width = geti(m, "width", 16) as usize;
    let depth = geti(m, "depth", 6) as usize;
    let preview = geti(m, "preview", 8) as usize;
    let seed = geti(m, "seed", 0) as u64;
    let out = m.get("out").cloned().unwrap_or_else(|| "replay.json".into());
    let p0 = m.get("p0").map(|p| load_model(p)).unwrap_or_else(|| Model::linear(&attack_preset()));
    let p1 = m.get("p1").map(|p| load_model(p)).unwrap_or_else(|| Model::linear(&attack_preset()));
    let models = [&p0, &p1];

    let mut games = [Game::new(seed, preview), Game::new(seed, preview)];
    let mut pending = [0i32, 0i32];
    let mut grng = Rng::new(seed.wrapping_add(777));
    let mut frames: Vec<String> = Vec::new();
    let mut pc = 0i32;

    while pc < pieces && !games[0].over && !games[1].over {
        let mut incoming = [0i32, 0i32];
        for p in 0..2 {
            if games[p].over {
                continue;
            }
            let plan = best_move(
                &games[p].board, &games[p].queue, games[p].hold,
                games[p].b2b, games[p].combo, models[p], width, depth,
            );
            match plan {
                None => games[p].over = true,
                Some((uh, pl)) => {
                    let atk = games[p].step(uh, &pl);
                    let lines = games[p].last_cleared;
                    let cancel = atk.min(pending[p]);
                    pending[p] -= cancel;
                    incoming[1 - p] += atk - cancel;
                    if lines == 0 && pending[p] > 0 {
                        let dump = pending[p].min(MAX_GARBAGE_PER_TURN);
                        let hole = grng.range(WIDTH);
                        games[p].add_garbage(dump as usize, hole);
                        pending[p] -= dump;
                        if collides(&games[p].board, games[p].queue[0], 0, SPAWN_X, SPAWN_Y) {
                            games[p].over = true;
                        }
                    }
                }
            }
        }
        pending[0] += incoming[0];
        pending[1] += incoming[1];
        pc += 1;
        frames.push(format!(
            "{{\"a\":{},\"b\":{},\"atkA\":{},\"atkB\":{},\"pendA\":{},\"pendB\":{}}}",
            rows_json(&games[0].board), rows_json(&games[1].board),
            games[0].attack, games[1].attack, pending[0], pending[1]
        ));
    }

    let winner = if games[0].over && !games[1].over {
        1
    } else if games[1].over && !games[0].over {
        0
    } else if games[0].attack > games[1].attack {
        0
    } else if games[1].attack > games[0].attack {
        1
    } else {
        2
    };

    let json = format!(
        "{{\"winner\":{},\"frames\":[{}]}}",
        winner,
        frames.join(",")
    );
    std::fs::write(&out, json).expect("write replay");
    println!("replay -> {} ({} turns, winner=P{})", out, frames.len(), winner);
}
