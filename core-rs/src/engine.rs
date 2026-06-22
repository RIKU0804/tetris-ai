//! Core Tetris engine: bitboard, SRS rotation, placement generation.
//!
//! Mirrors the Python reference implementation but uses fixed-size arrays and
//! integer bit tricks for speed. A board is `[u16; HEIGHT]`, one 10-bit row per
//! entry; bit `x` set means column `x` is filled.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

pub const WIDTH: usize = 10;
pub const HEIGHT: usize = 40;
pub const VISIBLE_HEIGHT: usize = 20;
pub const SPAWN_X: i8 = 3;
pub const SPAWN_Y: i8 = 18;
pub const FULL_ROW: u16 = (1 << WIDTH) - 1;

// Piece indices: 0=I 1=O 2=T 3=S 4=Z 5=J 6=L
pub const P_I: usize = 0;
pub const P_O: usize = 1;
pub const P_T: usize = 2;
pub const NAMES: [&str; 7] = ["I", "O", "T", "S", "Z", "J", "L"];

pub type Board = [u16; HEIGHT];
pub const EMPTY_BOARD: Board = [0u16; HEIGHT];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Spin {
    None,
    Mini,
    Full,
}

#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub piece: usize,
    pub rot: usize,
    pub x: i8,
    pub y: i8,
    pub spin: Spin,
}

// SRS cells: [piece][rotation][4 cells] as (local_x, local_y), y downward.
const SHAPES: [[[(i8, i8); 4]; 4]; 7] = [
    // I
    [
        [(0, 1), (1, 1), (2, 1), (3, 1)],
        [(2, 0), (2, 1), (2, 2), (2, 3)],
        [(0, 2), (1, 2), (2, 2), (3, 2)],
        [(1, 0), (1, 1), (1, 2), (1, 3)],
    ],
    // O
    [
        [(1, 0), (2, 0), (1, 1), (2, 1)],
        [(1, 0), (2, 0), (1, 1), (2, 1)],
        [(1, 0), (2, 0), (1, 1), (2, 1)],
        [(1, 0), (2, 0), (1, 1), (2, 1)],
    ],
    // T
    [
        [(1, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (2, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (1, 2)],
        [(1, 0), (0, 1), (1, 1), (1, 2)],
    ],
    // S
    [
        [(1, 0), (2, 0), (0, 1), (1, 1)],
        [(1, 0), (1, 1), (2, 1), (2, 2)],
        [(1, 1), (2, 1), (0, 2), (1, 2)],
        [(0, 0), (0, 1), (1, 1), (1, 2)],
    ],
    // Z
    [
        [(0, 0), (1, 0), (1, 1), (2, 1)],
        [(2, 0), (1, 1), (2, 1), (1, 2)],
        [(0, 1), (1, 1), (1, 2), (2, 2)],
        [(1, 0), (0, 1), (1, 1), (0, 2)],
    ],
    // J
    [
        [(0, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (2, 0), (1, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (2, 2)],
        [(1, 0), (1, 1), (0, 2), (1, 2)],
    ],
    // L
    [
        [(2, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (1, 2), (2, 2)],
        [(0, 1), (1, 1), (2, 1), (0, 2)],
        [(0, 0), (1, 0), (1, 1), (1, 2)],
    ],
];

fn kicks_jlstz(from: usize, to: usize) -> &'static [(i8, i8)] {
    match (from, to) {
        (0, 1) => &[(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
        (1, 0) => &[(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
        (1, 2) => &[(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
        (2, 1) => &[(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
        (2, 3) => &[(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
        (3, 2) => &[(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
        (3, 0) => &[(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
        (0, 3) => &[(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
        _ => &[],
    }
}

fn kicks_i(from: usize, to: usize) -> &'static [(i8, i8)] {
    match (from, to) {
        (0, 1) => &[(0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)],
        (1, 0) => &[(0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)],
        (1, 2) => &[(0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)],
        (2, 1) => &[(0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)],
        (2, 3) => &[(0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)],
        (3, 2) => &[(0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)],
        (3, 0) => &[(0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)],
        (0, 3) => &[(0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)],
        _ => &[],
    }
}

// Precomputed per-(piece,rotation) row masks: ([(row_offset, mask_at_x0); 4], len)
// plus (min_local_x, max_local_x) for wall bounds.
pub struct Tables {
    row_masks: [[([(i8, u16); 4], u8); 4]; 7],
    lx_bounds: [[(i8, i8); 4]; 7],
}

fn build_tables() -> Tables {
    let mut row_masks = [[([(0i8, 0u16); 4], 0u8); 4]; 7];
    let mut lx_bounds = [[(0i8, 0i8); 4]; 7];
    for p in 0..7 {
        for r in 0..4 {
            let cells = SHAPES[p][r];
            let mut rows = [(0i8, 0u16); 4];
            let mut n = 0usize;
            let mut minx = 127i8;
            let mut maxx = -128i8;
            for &(lx, ly) in cells.iter() {
                if lx < minx {
                    minx = lx;
                }
                if lx > maxx {
                    maxx = lx;
                }
                let mut found = false;
                for k in 0..n {
                    if rows[k].0 == ly {
                        rows[k].1 |= 1u16 << (lx as u32);
                        found = true;
                        break;
                    }
                }
                if !found {
                    rows[n] = (ly, 1u16 << (lx as u32));
                    n += 1;
                }
            }
            row_masks[p][r] = (rows, n as u8);
            lx_bounds[p][r] = (minx, maxx);
        }
    }
    Tables {
        row_masks,
        lx_bounds,
    }
}

static TABLES: OnceLock<Tables> = OnceLock::new();
#[inline]
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(build_tables)
}

#[inline]
fn shift_mask(mask: u16, x: i8) -> u16 {
    if x >= 0 {
        mask << (x as u32)
    } else {
        mask >> ((-x) as u32)
    }
}

#[inline]
pub fn collides(board: &Board, piece: usize, rot: usize, x: i8, y: i8) -> bool {
    let tb = tables();
    let (minlx, maxlx) = tb.lx_bounds[piece][rot];
    if x + minlx < 0 || x + maxlx >= WIDTH as i8 {
        return true;
    }
    let (rows, n) = &tb.row_masks[piece][rot];
    for k in 0..*n as usize {
        let (ly, mask) = rows[k];
        let ay = y + ly;
        if ay >= HEIGHT as i8 {
            return true;
        }
        if ay >= 0 {
            let sh = shift_mask(mask, x);
            if board[ay as usize] & sh != 0 {
                return true;
            }
        }
    }
    false
}

pub fn place(board: &Board, piece: usize, rot: usize, x: i8, y: i8) -> Board {
    let mut b = *board;
    let tb = tables();
    let (rows, n) = &tb.row_masks[piece][rot];
    for k in 0..*n as usize {
        let (ly, mask) = rows[k];
        let ay = y + ly;
        if ay >= 0 && (ay as usize) < HEIGHT {
            b[ay as usize] |= shift_mask(mask, x);
        }
    }
    b
}

pub fn clear_lines(board: &Board) -> (Board, usize) {
    let mut nb = [0u16; HEIGHT];
    let mut idx = HEIGHT;
    let mut cleared = 0usize;
    for y in (0..HEIGHT).rev() {
        if board[y] != FULL_ROW {
            idx -= 1;
            nb[idx] = board[y];
        } else {
            cleared += 1;
        }
    }
    (nb, cleared)
}

#[inline]
pub fn is_perfect_clear(board: &Board) -> bool {
    board.iter().all(|&r| r == 0)
}

#[inline]
fn cell_filled(board: &Board, x: i8, y: i8) -> bool {
    if x < 0 || x >= WIDTH as i8 || y >= HEIGHT as i8 {
        return true;
    }
    if y < 0 {
        return false;
    }
    (board[y as usize] >> (x as u32)) & 1 == 1
}

pub fn try_rotate(
    board: &Board,
    piece: usize,
    rot: usize,
    x: i8,
    y: i8,
    dir: i8,
) -> Option<(usize, i8, i8, usize)> {
    if piece == P_O {
        return None;
    }
    let new_rot = if dir > 0 { (rot + 1) % 4 } else { (rot + 3) % 4 };
    let offs = if piece == P_I {
        kicks_i(rot, new_rot)
    } else {
        kicks_jlstz(rot, new_rot)
    };
    for (idx, &(dx, dy)) in offs.iter().enumerate() {
        let (nx, ny) = (x + dx, y + dy);
        if !collides(board, piece, new_rot, nx, ny) {
            return Some((new_rot, nx, ny, idx));
        }
    }
    None
}

// front/back diagonal corner offsets around the T centre, per rotation.
const T_FRONT: [[(i8, i8); 2]; 4] = [
    [(-1, -1), (1, -1)],
    [(1, -1), (1, 1)],
    [(-1, 1), (1, 1)],
    [(-1, -1), (-1, 1)],
];
const T_BACK: [[(i8, i8); 2]; 4] = [
    [(-1, 1), (1, 1)],
    [(-1, -1), (-1, 1)],
    [(-1, -1), (1, -1)],
    [(1, -1), (1, 1)],
];

fn tspin_status(board: &Board, rot: usize, x: i8, y: i8, kick: usize) -> Spin {
    let cx = x + 1;
    let cy = y + 1;
    let mut front = 0;
    for &(dx, dy) in T_FRONT[rot].iter() {
        if cell_filled(board, cx + dx, cy + dy) {
            front += 1;
        }
    }
    let mut back = 0;
    for &(dx, dy) in T_BACK[rot].iter() {
        if cell_filled(board, cx + dx, cy + dy) {
            back += 1;
        }
    }
    if front + back < 3 {
        return Spin::None;
    }
    if front == 2 || kick == 4 {
        Spin::Full
    } else {
        Spin::Mini
    }
}

#[inline]
fn resting(board: &Board, piece: usize, rot: usize, x: i8, y: i8) -> bool {
    collides(board, piece, rot, x, y + 1)
}

fn surface_row(board: &Board) -> i32 {
    for y in 0..HEIGHT {
        if board[y] != 0 {
            return y as i32;
        }
    }
    HEIGHT as i32
}

pub fn generate_placements(board: &Board, piece: usize) -> Vec<Placement> {
    if collides(board, piece, 0, SPAWN_X, SPAWN_Y) {
        return Vec::new();
    }
    let sy = (surface_row(board) - 4).max(SPAWN_Y as i32) as i8;
    let mut start = (0usize, SPAWN_X, sy);
    if collides(board, piece, start.0, start.1, start.2) {
        start = (0, SPAWN_X, SPAWN_Y);
    }

    let mut visited: HashSet<(usize, i8, i8)> = HashSet::default();
    let mut queue: VecDeque<(usize, i8, i8)> = VecDeque::new();
    let mut cands: HashMap<(usize, i8, i8), (bool, usize)> = HashMap::default();

    visited.insert(start);
    queue.push_back(start);
    if resting(board, piece, start.0, start.1, start.2) {
        cands.insert(start, (false, 0));
    }

    while let Some((rot, x, y)) = queue.pop_front() {
        for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y + 1)] {
            if !collides(board, piece, rot, nx, ny) {
                let ns = (rot, nx, ny);
                if resting(board, piece, rot, nx, ny) {
                    cands.entry(ns).or_insert((false, 0));
                }
                if visited.insert(ns) {
                    queue.push_back(ns);
                }
            }
        }
        for dir in [1i8, -1] {
            if let Some((nr, nx, ny, kick)) = try_rotate(board, piece, rot, x, y, dir) {
                let ns = (nr, nx, ny);
                if resting(board, piece, nr, nx, ny) {
                    let e = cands.entry(ns).or_insert((false, 0));
                    e.0 = true;
                    if kick > e.1 {
                        e.1 = kick;
                    }
                }
                if visited.insert(ns) {
                    queue.push_back(ns);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(cands.len());
    for (&(rot, x, y), &(spin_possible, kick)) in cands.iter() {
        let spin = if piece == P_T && spin_possible {
            tspin_status(board, rot, x, y, kick)
        } else {
            Spin::None
        };
        out.push(Placement {
            piece,
            rot,
            x,
            y,
            spin,
        });
    }
    out
}

pub fn lock_placement(board: &Board, pl: &Placement) -> (Board, usize, bool) {
    let filled = place(board, pl.piece, pl.rot, pl.x, pl.y);
    let (nb, lines) = clear_lines(&filled);
    let pc = lines > 0 && is_perfect_clear(&nb);
    (nb, lines, pc)
}

/// Positional features computed from a board.
pub struct Features {
    pub agg_height: i32,
    pub max_height: i32,
    pub holes: i32,
    pub hole_depth: i32,
    pub bumpiness: i32,
    pub well_secondary: i32,
    pub tetris_ready: i32,
    pub row_transitions: i32,
    pub column_transitions: i32,
}

pub fn board_features(board: &Board) -> Features {
    // transpose to per-column bits (bit y set = filled)
    let mut col = [0u64; WIDTH];
    for y in 0..HEIGHT {
        let mut row = board[y];
        while row != 0 {
            let x = row.trailing_zeros() as usize;
            col[x] |= 1u64 << y;
            row &= row - 1;
        }
    }

    let mut heights = [0i32; WIDTH];
    let mut holes = 0i32;
    let mut hole_depth = 0i32;
    let mut max_height = 0i32;
    let mut column_transitions = 0i32;
    let floor = 1u64 << HEIGHT;
    let ct_mask = floor - 1;
    for x in 0..WIDTH {
        let c = col[x];
        if c == 0 {
            column_transitions += 1;
            continue;
        }
        let top = c.trailing_zeros() as i32;
        let h = HEIGHT as i32 - top;
        heights[x] = h;
        if h > max_height {
            max_height = h;
        }
        let ch = h - c.count_ones() as i32;
        if ch > 0 {
            holes += ch;
            hole_depth += h;
        }
        let full = c | floor;
        column_transitions += ((full ^ (full >> 1)) & ct_mask).count_ones() as i32;
    }

    let agg_height: i32 = heights.iter().sum();

    let mut bumpiness = 0i32;
    for x in 0..WIDTH - 1 {
        bumpiness += (heights[x] - heights[x + 1]).abs();
    }

    let mut well_sum = 0i32;
    let mut well_best = 0i32;
    for x in 0..WIDTH {
        let left = if x > 0 { heights[x - 1] } else { HEIGHT as i32 };
        let right = if x < WIDTH - 1 {
            heights[x + 1]
        } else {
            HEIGHT as i32
        };
        let depth = left.min(right) - heights[x];
        if depth > 0 {
            let cum = depth * (depth + 1) / 2;
            well_sum += cum;
            if cum > well_best {
                well_best = cum;
            }
        }
    }
    let well_secondary = well_sum - well_best;

    // tetris readiness: rows that are full except one column, grouped by column
    let mut near = [0i32; WIDTH];
    let mut tetris_ready = 0i32;
    for y in 0..HEIGHT {
        let row = board[y];
        if row != FULL_ROW && row.count_ones() as usize == WIDTH - 1 {
            let col_i = (FULL_ROW ^ row).trailing_zeros() as usize;
            near[col_i] += 1;
            if near[col_i] > tetris_ready {
                tetris_ready = near[col_i];
            }
        }
    }

    let mut row_transitions = 0i32;
    let rw = 1u32 << (WIDTH + 1);
    let gap = (1u32 << (WIDTH + 1)) - 1;
    for y in 0..HEIGHT {
        let row = board[y];
        if row != 0 {
            let b = 1u32 | ((row as u32) << 1) | rw;
            row_transitions += ((b ^ (b >> 1)) & gap).count_ones() as i32;
        }
    }

    Features {
        agg_height,
        max_height,
        holes,
        hole_depth,
        bumpiness,
        well_secondary,
        tetris_ready,
        row_transitions,
        column_transitions,
    }
}
