//! Tetris Bot Protocol (TBP) support: speak JSON-over-stdio so the bot can plug
//! into any TBP frontend / referee.
//!
//! Coordinate convention: TBP locations use a bottom-origin (x, y) at the piece's
//! SRS rotation centre. We map that to/from our internal top-left box origin via
//! the 3x3 box centre `(x+1, y+1)`. This is exact for J/L/T/S/Z; the I and O
//! centre conventions in the public MVP spec are under-specified, so those
//! offsets may need verifying against a specific frontend (isolated in
//! `to_tbp_xy` / `from_tbp_xy` for easy adjustment).

use std::collections::HashMap;
use std::io::{self, BufRead, Write};

use crate::engine::{lock_placement, Board, Placement, Spin, EMPTY_BOARD, HEIGHT, NAMES, WIDTH};
use crate::eval::{attack_preset, Model};
use crate::json::{self, Json};
use crate::{best_move, geti, load_model};

fn piece_index(name: &str) -> Option<usize> {
    NAMES.iter().position(|&n| n == name)
}

fn orientation_name(rot: usize) -> &'static str {
    ["north", "east", "south", "west"][rot]
}

fn orientation_index(name: &str) -> usize {
    match name {
        "east" => 1,
        "south" => 2,
        "west" => 3,
        _ => 0, // north
    }
}

fn spin_name(s: Spin) -> &'static str {
    match s {
        Spin::None => "none",
        Spin::Mini => "mini",
        Spin::Full => "full",
    }
}

fn spin_from(name: &str) -> Spin {
    match name {
        "mini" => Spin::Mini,
        "full" => Spin::Full,
        _ => Spin::None,
    }
}

// internal box-origin (x, y) -> TBP centre (x, y) (bottom-origin)
fn to_tbp_xy(ix: i8, iy: i8) -> (i64, i64) {
    (ix as i64 + 1, HEIGHT as i64 - 2 - iy as i64)
}

// TBP centre (x, y) -> internal box-origin (x, y)
fn from_tbp_xy(tx: i64, ty: i64) -> (i8, i8) {
    ((tx - 1) as i8, (HEIGHT as i64 - 2 - ty) as i8)
}

fn parse_board(arr: &[Json]) -> Board {
    let mut board = EMPTY_BOARD;
    for (k, row) in arr.iter().enumerate() {
        if k >= HEIGHT {
            break;
        }
        let internal_row = HEIGHT - 1 - k; // arr[0] = bottom = internal row 39
        if let Some(cells) = row.as_arr() {
            for (x, cell) in cells.iter().enumerate() {
                if x >= WIDTH {
                    break;
                }
                if !cell.is_null() {
                    board[internal_row] |= 1u16 << x;
                }
            }
        }
    }
    board
}

fn parse_queue(v: &Json) -> Vec<usize> {
    v.as_arr()
        .map(|a| a.iter().filter_map(|p| p.as_str().and_then(piece_index)).collect())
        .unwrap_or_default()
}

struct TbpState {
    board: Board,
    hold: Option<usize>,
    queue: Vec<usize>,
    b2b: i32,
    combo: i32,
    model: Model,
    width: usize,
    depth: usize,
}

impl TbpState {
    fn new(model: Model, width: usize, depth: usize) -> Self {
        TbpState {
            board: EMPTY_BOARD,
            hold: None,
            queue: Vec::new(),
            b2b: 0,
            combo: 0,
            model,
            width,
            depth,
        }
    }

    fn handle_start(&mut self, msg: &Json) {
        self.board = msg.get("board").and_then(Json::as_arr).map(|a| parse_board(a)).unwrap_or(EMPTY_BOARD);
        self.queue = msg.get("queue").map(parse_queue).unwrap_or_default();
        self.hold = msg
            .get("hold")
            .and_then(|h| if h.is_null() { None } else { h.as_str().and_then(piece_index) });
        self.combo = msg.get("combo").and_then(Json::as_i64).unwrap_or(0) as i32;
        self.b2b = if msg.get("back_to_back").and_then(Json::as_bool).unwrap_or(false) {
            1
        } else {
            0
        };
    }

    fn handle_new_piece(&mut self, msg: &Json) {
        if let Some(p) = msg.get("piece").and_then(Json::as_str).and_then(piece_index) {
            self.queue.push(p);
        }
    }

    fn handle_suggest(&self) {
        let plan = best_move(
            &self.board, &self.queue, self.hold, self.b2b, self.combo,
            &self.model, self.width, self.depth,
        );
        let moves = match plan {
            Some((_use_hold, pl)) => {
                let (tx, ty) = to_tbp_xy(pl.x, pl.y);
                format!(
                    "{{\"location\":{{\"type\":\"{}\",\"orientation\":\"{}\",\"x\":{},\"y\":{}}},\"spin\":\"{}\"}}",
                    NAMES[pl.piece], orientation_name(pl.rot), tx, ty, spin_name(pl.spin)
                )
            }
            None => String::new(),
        };
        send_line(&format!("{{\"type\":\"suggestion\",\"moves\":[{}]}}", moves));
    }

    fn handle_play(&mut self, msg: &Json) {
        let mv = match msg.get("move") {
            Some(m) => m,
            None => return,
        };
        let loc = match mv.get("location") {
            Some(l) => l,
            None => return,
        };
        let placed = match loc.get("type").and_then(Json::as_str).and_then(piece_index) {
            Some(p) => p,
            None => return,
        };
        let rot = loc.get("orientation").and_then(Json::as_str).map(orientation_index).unwrap_or(0);
        let tx = loc.get("x").and_then(Json::as_i64).unwrap_or(0);
        let ty = loc.get("y").and_then(Json::as_i64).unwrap_or(0);
        let spin = spin_from(mv.get("spin").and_then(Json::as_str).unwrap_or("none"));
        let (ix, iy) = from_tbp_xy(tx, ty);

        // reconcile hold so that queue[0] == placed
        if self.queue.first() != Some(&placed) {
            match self.hold {
                None => {
                    if !self.queue.is_empty() {
                        self.hold = Some(self.queue.remove(0));
                    }
                }
                Some(h) => {
                    if let Some(front) = self.queue.first_mut() {
                        self.hold = Some(*front);
                        *front = h;
                    }
                }
            }
        }

        let pl = Placement { piece: placed, rot, x: ix, y: iy, spin };
        let (nb, lines, _pc) = lock_placement(&self.board, &pl);
        self.board = nb;
        let difficult = lines == 4 || (spin != Spin::None && lines > 0);
        if lines > 0 {
            self.combo += 1;
            self.b2b = if difficult { self.b2b + 1 } else { 0 };
        } else {
            self.combo = 0;
        }
        if !self.queue.is_empty() {
            self.queue.remove(0);
        }
    }
}

fn send_line(s: &str) {
    let out = io::stdout();
    let mut lock = out.lock();
    let _ = writeln!(lock, "{}", s);
    let _ = lock.flush();
}

fn send_info() {
    send_line(
        "{\"type\":\"info\",\"name\":\"RikuBot\",\"version\":\"0.1\",\"author\":\"riku\",\"features\":[]}",
    );
}

fn model_of(m: &HashMap<String, String>) -> Model {
    m.get("weights")
        .map(|p| load_model(p))
        .unwrap_or_else(|| Model::linear(&attack_preset()))
}

pub fn cmd_tbp(m: &HashMap<String, String>) {
    let width = geti(m, "width", 16) as usize;
    let depth = geti(m, "depth", 6) as usize;
    let mut state = TbpState::new(model_of(m), width, depth);

    send_info();
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let msg = match json::parse(&line) {
            Some(m) => m,
            None => continue,
        };
        let typ = msg.get("type").and_then(Json::as_str).unwrap_or("");
        match typ {
            "rules" => send_line("{\"type\":\"ready\"}"),
            "start" => state.handle_start(&msg),
            "suggest" => state.handle_suggest(),
            "play" => state.handle_play(&msg),
            "new_piece" => state.handle_new_piece(&msg),
            "stop" => {}
            "quit" => break,
            _ => {}
        }
    }
}

/// Self-test: drive a scripted TBP exchange through the parser + handlers so the
/// output format and best_move integration can be eyeballed without a frontend.
pub fn cmd_tbp_selftest(m: &HashMap<String, String>) {
    let mut state = TbpState::new(model_of(m), geti(m, "width", 16) as usize, geti(m, "depth", 6) as usize);
    send_info();
    // an empty 4-row board with a queue; expect a sane suggestion for the T.
    let start = r#"{"type":"start","hold":null,"queue":["T","I","O","S","Z","J","L"],"combo":0,"back_to_back":false,"board":[[null,null,null,null,null,null,null,null,null,null],[null,null,null,null,null,null,null,null,null,null],[null,null,null,null,null,null,null,null,null,null],[null,null,null,null,null,null,null,null,null,null]]}"#;
    let msg = json::parse(start).expect("parse start");
    state.handle_start(&msg);
    eprintln!("[selftest] parsed queue = {:?}, hold = {:?}", state.queue, state.hold);
    state.handle_suggest();
    eprintln!("[selftest] OK");
}
