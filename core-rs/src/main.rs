//! Fast Tetris AI core: game, beam search, self-play, and a parallel GA tuner.
//! Zero external dependencies (see Cargo.toml for why).
//!
//!   cargo run --release -- bench --weights tuned.json --games 5 --pieces 300 --width 48 --depth 6
//!   cargo run --release -- tune  --init tuned.json --out tuned_rs.json --pop 40 --gens 60 --width 16 --depth 5

mod engine;
mod eval;
mod json;
mod tbp;
mod vs;

use std::collections::HashMap;
use std::env;
use std::thread;
use std::time::Instant;

use engine::{
    board_features, collides, generate_placements, lock_placement, Board, Placement, Spin,
    EMPTY_BOARD, FULL_ROW, HEIGHT, SPAWN_X, SPAWN_Y,
};
use eval::{attack_preset, Model, Weights, WEIGHT_NAMES};

const DEATH: f64 = -1e9;

// ---------------------------------------------------------------------------
// Tiny deterministic PRNG (SplitMix64)
// ---------------------------------------------------------------------------

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed }
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0
    }
    #[inline]
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    #[inline]
    fn boolean(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
    fn shuffle<T>(&mut self, s: &mut [T]) {
        let mut i = s.len();
        while i > 1 {
            i -= 1;
            let j = self.range(i + 1);
            s.swap(i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// 7-bag + game state
// ---------------------------------------------------------------------------

struct Bag {
    rng: Rng,
    bag: Vec<usize>,
}

impl Bag {
    fn new(seed: u64) -> Self {
        Bag {
            rng: Rng::new(seed),
            bag: Vec::new(),
        }
    }
    fn next(&mut self) -> usize {
        if self.bag.is_empty() {
            self.bag = vec![0, 1, 2, 3, 4, 5, 6];
            self.rng.shuffle(&mut self.bag);
        }
        self.bag.pop().unwrap()
    }
}

const ATTACK_NONE: [i32; 5] = [0, 0, 1, 2, 4];
const ATTACK_TSPIN: [i32; 4] = [0, 2, 4, 6];
const ATTACK_MINI: [i32; 3] = [0, 1, 2];
const COMBO: [i32; 12] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5];

struct Game {
    board: Board,
    hold: Option<usize>,
    queue: Vec<usize>,
    preview: usize,
    bag: Bag,
    b2b: i32,
    combo: i32,
    lines: i32,
    pieces: i32,
    attack: i32,
    tetrises: i32,
    tspins: i32,
    pcs: i32,
    last_cleared: usize,
    over: bool,
}

impl Game {
    fn new(seed: u64, preview: usize) -> Self {
        let mut bag = Bag::new(seed);
        let queue: Vec<usize> = (0..preview + 1).map(|_| bag.next()).collect();
        Game {
            board: EMPTY_BOARD,
            hold: None,
            queue,
            preview,
            bag,
            b2b: 0,
            combo: 0,
            lines: 0,
            pieces: 0,
            attack: 0,
            tetrises: 0,
            tspins: 0,
            pcs: 0,
            last_cleared: 0,
            over: false,
        }
    }

    fn refill(&mut self) {
        while self.queue.len() < self.preview + 1 {
            let p = self.bag.next();
            self.queue.push(p);
        }
    }

    fn do_hold(&mut self) {
        match self.hold {
            None => {
                let a = self.queue.remove(0);
                self.hold = Some(a);
                self.refill();
            }
            Some(h) => {
                let a = self.queue[0];
                self.queue[0] = h;
                self.hold = Some(a);
            }
        }
    }

    /// Place a piece; returns the attack (garbage lines) sent this move.
    fn step(&mut self, use_hold: bool, pl: &Placement) -> i32 {
        if self.over {
            return 0;
        }
        if use_hold {
            self.do_hold();
        }
        let (nb, lines, pc) = lock_placement(&self.board, pl);
        self.board = nb;
        self.pieces += 1;
        self.lines += lines as i32;
        self.last_cleared = lines;
        let atk = self.apply_clear(lines, pl.spin, pc);
        self.queue.remove(0);
        self.refill();
        if collides(&self.board, self.queue[0], 0, SPAWN_X, SPAWN_Y) {
            self.over = true;
        }
        atk
    }

    fn apply_clear(&mut self, lines: usize, spin: Spin, pc: bool) -> i32 {
        let difficult = lines == 4 || (spin != Spin::None && lines > 0);
        if spin != Spin::None && lines > 0 {
            self.tspins += 1;
        }
        if lines == 4 {
            self.tetrises += 1;
        }
        if lines > 0 {
            self.combo += 1;
            let mut attack = match spin {
                Spin::Full => ATTACK_TSPIN[lines.min(3)],
                Spin::Mini => ATTACK_MINI[lines.min(2)],
                Spin::None => ATTACK_NONE[lines.min(4)],
            };
            if difficult && self.b2b > 0 {
                attack += 1;
            }
            attack += COMBO[(self.combo as usize).min(COMBO.len() - 1)];
            if pc {
                attack += 10;
                self.pcs += 1;
            }
            self.b2b = if difficult { self.b2b + 1 } else { 0 };
            self.attack += attack;
            attack
        } else {
            self.combo = 0;
            0
        }
    }

    /// Add `n` garbage rows at the bottom (one hole column), pushing the stack up.
    fn add_garbage(&mut self, n: usize, hole: usize) {
        if n == 0 {
            return;
        }
        let grow = FULL_ROW ^ (1u16 << hole);
        let mut nb = [0u16; HEIGHT];
        for y in 0..HEIGHT {
            if y >= n {
                nb[y - n] = self.board[y];
            }
        }
        for y in (HEIGHT - n)..HEIGHT {
            nb[y] = grow;
        }
        self.board = nb;
    }
}

// ---------------------------------------------------------------------------
// Beam search
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Node {
    board: Board,
    qi: usize,
    hold: Option<usize>,
    b2b: i32,
    combo: i32,
    first: Option<(bool, Placement)>,
    reward: f64,
    rank: f64,
}

#[inline]
fn pscore(board: &Board, m: &Model) -> f64 {
    m.positional(&board_features(board))
}

fn hold_options(
    queue: &[usize],
    qi: usize,
    hold: Option<usize>,
) -> Vec<(bool, usize, usize, Option<usize>)> {
    let mut out = Vec::with_capacity(2);
    let n = queue.len();
    if qi >= n {
        return out;
    }
    let active = queue[qi];
    out.push((false, active, qi + 1, hold));
    match hold {
        None => {
            if qi + 1 < n {
                out.push((true, queue[qi + 1], qi + 2, Some(active)));
            }
        }
        Some(h) => out.push((true, h, qi + 1, Some(active))),
    }
    out
}

fn expand(node: &Node, queue: &[usize], m: &Model, cache: &mut HashMap<Board, f64>) -> Option<Vec<Node>> {
    if node.qi >= queue.len() {
        return None;
    }
    let mut children = Vec::new();
    for (use_hold, piece, nqi, nhold) in hold_options(queue, node.qi, node.hold) {
        for pl in generate_placements(&node.board, piece) {
            let (nb, lines, pc) = lock_placement(&node.board, &pl);
            let (imm, nb2b, ncombo) = m.line_reward(lines, pl.spin, pc, node.b2b, node.combo);
            let reward = node.reward + imm;
            let first = node.first.or(Some((use_hold, pl)));
            let ps = match cache.get(&nb) {
                Some(&v) => v,
                None => {
                    let v = pscore(&nb, m);
                    cache.insert(nb, v);
                    v
                }
            };
            children.push(Node {
                board: nb,
                qi: nqi,
                hold: nhold,
                b2b: nb2b,
                combo: ncombo,
                first,
                reward,
                rank: reward + ps,
            });
        }
    }
    Some(children)
}

fn best_move(
    board: &Board,
    queue: &[usize],
    hold: Option<usize>,
    b2b: i32,
    combo: i32,
    m: &Model,
    width: usize,
    depth: usize,
) -> Option<(bool, Placement)> {
    if queue.is_empty() {
        return None;
    }
    let root = Node {
        board: *board,
        qi: 0,
        hold,
        b2b,
        combo,
        first: None,
        reward: 0.0,
        rank: pscore(board, m),
    };
    let mut beam = vec![root];
    let mut cache: HashMap<Board, f64> = HashMap::default();

    for _ in 0..depth.max(1) {
        let mut nxt: Vec<Node> = Vec::new();
        let mut expanded = false;
        for node in &beam {
            match expand(node, queue, m, &mut cache) {
                None => nxt.push(*node),
                Some(children) => {
                    if children.is_empty() {
                        let mut n = *node;
                        n.rank = DEATH;
                        nxt.push(n);
                    } else {
                        expanded = true;
                        nxt.extend(children);
                    }
                }
            }
        }
        if nxt.is_empty() {
            break;
        }
        let mut best_by: HashMap<(Board, Option<usize>), Node> = HashMap::default();
        for node in nxt {
            let sig = (node.board, node.hold);
            match best_by.get(&sig) {
                Some(cur) if cur.rank >= node.rank => {}
                _ => {
                    best_by.insert(sig, node);
                }
            }
        }
        let mut pruned: Vec<Node> = best_by.into_values().collect();
        pruned.sort_by(|a, b| b.rank.partial_cmp(&a.rank).unwrap());
        pruned.truncate(width);
        beam = pruned;
        if !expanded {
            break;
        }
    }

    beam.iter()
        .max_by(|a, b| a.rank.partial_cmp(&b.rank).unwrap())
        .and_then(|n| n.first)
}

// ---------------------------------------------------------------------------
// Self-play + fitness
// ---------------------------------------------------------------------------

fn play_game(seed: u64, max_pieces: i32, m: &Model, width: usize, depth: usize, preview: usize) -> Game {
    let mut g = Game::new(seed, preview);
    while !g.over && g.pieces < max_pieces {
        match best_move(&g.board, &g.queue, g.hold, g.b2b, g.combo, m, width, depth) {
            Some((uh, pl)) => {
                g.step(uh, &pl);
            }
            None => {
                g.over = true;
                break;
            }
        }
    }
    g
}

fn game_score(g: &Game, max_pieces: i32) -> f64 {
    let mut s = g.attack as f64 + 0.3 * g.lines as f64;
    if g.over && g.pieces < max_pieces {
        s -= 8.0;
    }
    s
}

fn evaluate_model(
    m: &Model,
    seeds: &[u64],
    pieces: i32,
    width: usize,
    depth: usize,
    preview: usize,
) -> f64 {
    let total: f64 = seeds
        .iter()
        .map(|&s| game_score(&play_game(s, pieces, m, width, depth, preview), pieces))
        .sum();
    total / seeds.len() as f64
}

// ---------------------------------------------------------------------------
// JSON weights I/O (flat object of named f64), compatible with Python tuned.json
// ---------------------------------------------------------------------------

fn parse_field(text: &str, name: &str) -> Option<f64> {
    let key = format!("\"{}\"", name);
    let i = text.find(&key)?;
    let after = &text[i + key.len()..];
    let c = after.find(':')?;
    let rest = after[c + 1..].trim_start();
    let end = rest
        .find(|ch: char| !(ch.is_ascii_digit() || ch == '-' || ch == '+' || ch == '.' || ch == 'e' || ch == 'E'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn load_weights(path: &str) -> Weights {
    let text = std::fs::read_to_string(path).expect("read weights file");
    let v: Vec<f64> = WEIGHT_NAMES
        .iter()
        .map(|n| parse_field(&text, n).unwrap_or(0.0))
        .collect();
    Weights::from_vec(&v)
}

fn save_weights(w: &Weights, path: &str) {
    let v = w.as_vec();
    let mut s = String::from("{\n");
    for (i, name) in WEIGHT_NAMES.iter().enumerate() {
        s.push_str(&format!("  \"{}\": {}", name, v[i]));
        if i + 1 < WEIGHT_NAMES.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("}\n");
    std::fs::write(path, s).expect("write weights file");
}

/// Save a parameter vector. hidden==0 -> named-field linear JSON (backward
/// compatible); hidden>0 -> {"hidden":H,"params":[...]}.
fn save_model_vec(params: &[f64], hidden: usize, path: &str) {
    if hidden == 0 {
        save_weights(&Weights::from_vec(params), path);
        return;
    }
    let mut s = format!("{{\"hidden\":{},\"params\":[", hidden);
    for (i, v) in params.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{}", v));
    }
    s.push_str("]}\n");
    std::fs::write(path, s).expect("write model file");
}

fn load_model(path: &str) -> Model {
    let text = std::fs::read_to_string(path).expect("read model file");
    if let Some(j) = json::parse(&text) {
        if let (Some(h), Some(arr)) = (
            j.get("hidden").and_then(|x| x.as_i64()),
            j.get("params").and_then(|x| x.as_arr()),
        ) {
            let params: Vec<f64> = arr.iter().map(|v| v.as_f64()).collect();
            return Model::from_params(params, h as usize);
        }
    }
    Model::linear(&load_weights(path)) // fall back to named-field linear
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

fn parse_kv(args: &[String]) -> HashMap<String, String> {
    let mut m = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(key) = args[i].strip_prefix("--") {
            if i + 1 < args.len() {
                m.insert(key.to_string(), args[i + 1].clone());
                i += 2;
            } else {
                m.insert(key.to_string(), "true".to_string());
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    m
}

fn geti(m: &HashMap<String, String>, k: &str, d: i64) -> i64 {
    m.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn getf(m: &HashMap<String, String>, k: &str, d: f64) -> f64 {
    m.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn model_from_args(m: &HashMap<String, String>) -> (Model, String) {
    match m.get("weights") {
        Some(p) => (load_model(p), p.clone()),
        None => (Model::linear(&attack_preset()), "attack".to_string()),
    }
}

fn cmd_bench(m: &HashMap<String, String>) {
    let games = geti(m, "games", 1) as u64;
    let pieces = geti(m, "pieces", 300) as i32;
    let width = geti(m, "width", 32) as usize;
    let depth = geti(m, "depth", 5) as usize;
    let preview = geti(m, "preview", 5) as usize;
    let seed0 = geti(m, "seed", 0) as u64;
    let (model, label) = model_from_args(m);

    let start = Instant::now();
    let (mut tp, mut tl, mut ta, mut tt, mut ts, mut tpc, mut topped) =
        (0i64, 0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
    for g in 0..games {
        let game = play_game(seed0 + g, pieces, &model, width, depth, preview);
        tp += game.pieces as i64;
        tl += game.lines as i64;
        ta += game.attack as i64;
        tt += game.tetrises as i64;
        ts += game.tspins as i64;
        tpc += game.pcs as i64;
        if game.over {
            topped += 1;
        }
        println!(
            "game {:>2}: {:>4} pieces | {:>4} lines | {:>3} tetris | {:>3} t-spin | {:>4} atk | {} PC | {}",
            g + 1, game.pieces, game.lines, game.tetrises, game.tspins, game.attack, game.pcs,
            if game.over { "TOPPED OUT" } else { "survived" }
        );
    }
    let elapsed = start.elapsed().as_secs_f64();
    let pps = tp as f64 / elapsed;
    let lpp = tl as f64 / tp.max(1) as f64;
    println!("{}", "-".repeat(64));
    println!("weights={} width={} depth={} games={}", label, width, depth, games);
    println!("total: {} pieces, {} lines, {} tetrises, {} t-spins, {} PC", tp, tl, tt, ts, tpc);
    println!("top-out games: {}/{}", topped, games);
    println!("lines/piece: {:.3}  (efficiency {:.1}% of max)", lpp, 100.0 * lpp / 0.4);
    println!("attack/piece (APP): {:.3}", ta as f64 / tp.max(1) as f64);
    println!("speed: {:.0} pieces/sec ({:.1}s for {} pieces)", pps, elapsed, tp);
}

fn tournament(scored: &[(f64, Vec<f64>)], rng: &mut Rng) -> Vec<f64> {
    let mut best: Option<&(f64, Vec<f64>)> = None;
    for _ in 0..3 {
        let cand = &scored[rng.range(scored.len())];
        if best.map_or(true, |b| cand.0 > b.0) {
            best = Some(cand);
        }
    }
    best.unwrap().1.clone()
}

fn crossover(a: &[f64], b: &[f64], rng: &mut Rng) -> Vec<f64> {
    a.iter()
        .zip(b.iter())
        .map(|(&ga, &gb)| {
            if rng.f64() < 0.25 {
                (ga + gb) / 2.0
            } else if rng.boolean() {
                ga
            } else {
                gb
            }
        })
        .collect()
}

fn mutate(v: &mut [f64], rng: &mut Rng, rate: f64, scale: f64) {
    for g in v.iter_mut() {
        if rng.f64() < rate {
            let sigma = g.abs() * scale + 0.3;
            *g += rng.f64() * 2.0 * sigma - sigma;
        }
    }
}

/// Generic genetic algorithm. `fitness` maps a weight vector to a score (higher
/// is better) and must be `Sync` so it can run across threads. Used by both the
/// solo tuner and the VS tuner.
pub fn run_ga<F>(
    base: Vec<f64>,
    pop_size: usize,
    gens: usize,
    elite: usize,
    mrate: f64,
    mscale: f64,
    seed: u64,
    out: &str,
    hidden: usize,
    fitness: &F,
) where
    F: Fn(&[f64]) -> f64 + Sync,
{
    let mut rng = Rng::new(seed);
    let mut pop: Vec<Vec<f64>> = vec![base.clone()];
    for _ in 1..pop_size {
        let mut ind = base.clone();
        mutate(&mut ind, &mut rng, 0.8, 0.4);
        pop.push(ind);
    }

    let nthreads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mut best_fit = f64::NEG_INFINITY;

    for gen in 0..gens {
        let chunk_size = (pop.len() + nthreads - 1) / nthreads;
        let results: Vec<Vec<f64>> = thread::scope(|s| {
            let handles: Vec<_> = pop
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || chunk.iter().map(|ind| fitness(ind.as_slice())).collect::<Vec<f64>>())
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let fits: Vec<f64> = results.into_iter().flatten().collect();

        let mut scored: Vec<(f64, Vec<f64>)> =
            fits.iter().cloned().zip(pop.iter().cloned()).collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        let mean: f64 = fits.iter().sum::<f64>() / fits.len() as f64;
        let mut flag = "";
        if scored[0].0 > best_fit {
            best_fit = scored[0].0;
            save_model_vec(&scored[0].1, hidden, out);
            flag = "  <- saved";
        }
        println!(
            "gen {:>3}/{}: best {:7.2} | mean {:7.2} | overall {:7.2}{}",
            gen + 1, gens, scored[0].0, mean, best_fit, flag
        );

        let mut next: Vec<Vec<f64>> = scored.iter().take(elite).map(|s| s.1.clone()).collect();
        while next.len() < pop_size {
            let pa = tournament(&scored, &mut rng);
            let pb = tournament(&scored, &mut rng);
            let mut child = crossover(&pa, &pb, &mut rng);
            mutate(&mut child, &mut rng, mrate, mscale);
            next.push(child);
        }
        pop = next;
    }

    println!("{}", "-".repeat(60));
    println!("best fitness {:.2}  ->  saved to {}", best_fit, out);
}

/// Re-derive the linear (9 positional + 11 reward) weights from any model.
pub fn model_linear_weights(model: &Model) -> Weights {
    let p = &model.params;
    let mut v = p[0..9].to_vec();
    v.extend_from_slice(&p[p.len() - 11..]);
    Weights::from_vec(&v)
}

/// Build a GA starting vector for the target `hidden` size from --init / preset.
pub fn build_base(m: &HashMap<String, String>, hidden: usize) -> Vec<f64> {
    let init = match m.get("init") {
        Some(p) => load_model(p),
        None => Model::linear(&attack_preset()),
    };
    if init.hidden == hidden {
        init.params
    } else {
        let lw = model_linear_weights(&init);
        if hidden == 0 {
            lw.as_vec()
        } else {
            Model::warmstart(&lw, hidden)
        }
    }
}

fn cmd_tune(m: &HashMap<String, String>) {
    let pop_size = geti(m, "pop", 24) as usize;
    let gens = geti(m, "gens", 30) as usize;
    let games = geti(m, "games", 5) as usize;
    let pieces = geti(m, "pieces", 120) as i32;
    let width = geti(m, "width", 16) as usize;
    let depth = geti(m, "depth", 5) as usize;
    let preview = geti(m, "preview", 5) as usize;
    let elite = geti(m, "elite", 3) as usize;
    let mrate = getf(m, "mutate", 0.25);
    let mscale = getf(m, "scale", 0.25);
    let hidden = geti(m, "hidden", 0) as usize;
    let seed = geti(m, "seed", 1) as u64;
    let out = m.get("out").cloned().unwrap_or_else(|| "tuned_rs.json".into());

    let base = build_base(m, hidden);
    let seeds: Vec<u64> = (0..games as u64).map(|i| seed + i).collect();

    let fitness = |ind: &[f64]| {
        evaluate_model(&Model::from_params(ind.to_vec(), hidden), &seeds, pieces, width, depth, preview)
    };
    run_ga(base, pop_size, gens, elite, mrate, mscale, seed, &out, hidden, &fitness);
}

fn main() {
    let argv: Vec<String> = env::args().collect();
    let sub = argv.get(1).map(|s| s.as_str()).unwrap_or("bench");
    let rest: Vec<String> = if argv.len() > 2 { argv[2..].to_vec() } else { Vec::new() };
    let m = parse_kv(&rest);
    match sub {
        "bench" => cmd_bench(&m),
        "tune" => cmd_tune(&m),
        "vs" => vs::cmd_vs(&m),
        "vs-tune" => vs::cmd_vs_tune(&m),
        "vs-replay" => vs::cmd_vs_replay(&m),
        "tbp" => tbp::cmd_tbp(&m),
        "tbp-selftest" => tbp::cmd_tbp_selftest(&m),
        other => eprintln!(
            "unknown subcommand '{}'. use: bench | tune | vs | vs-tune | tbp | tbp-selftest",
            other
        ),
    }
}
