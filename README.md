# Tetris AI

A strong, self-contained Tetris bot — a fast **Rust** engine + beam-search AI, with a
**Python** reference implementation and visualizer. Plays at a high level: builds
Tetrises, T-spins, Perfect Clears, and fights versus matches with garbage.

It also speaks the **Tetris Bot Protocol (TBP)**, so it can plug into TBP frontends
and bot arenas.

> ⚠️ **Not a cheat for commercial games.** This bot runs against a Tetris
> environment *you* control (like the open-source Cold Clear, MisaMino, etc.).
> Do not use it to auto-play online matches in commercial games — that's cheating
> against other players and a terms-of-service violation. Build and battle bots in
> their own arena instead.

---

## 概要（日本語）

自分で制御できる環境で動く、強いテトリスAIです。**Rust製の高速コア**（ビームサーチ＋
評価関数）と、**Python製の参照実装＋可視化**の二本立て。T-spin・Tetris・Perfect Clear・
B2Bを狙い、**おじゃまの飛び交うVS対戦**もできます。評価関数は**遺伝的アルゴリズムで
自動チューニング**（ソロ／対戦）。**TBP対応**でbotアリーナにも繋げます。

**最短で動かす:**
```bash
# Rust（強い・速い）
cd core-rs && cargo build --release && cd ..
core-rs/target/release/tetris-core bench --weights weights/champion-vs.json --games 5 --pieces 300 --depth 6

# Python（参照実装・観賞用）
python benchmark.py                       # 強さを計測
pip install pygame && python play_ai.py   # AIのプレイを観る
```
市販ゲームの自動操作（ボット）には使わないでください（チート・規約違反）。

---

## Features

- **Guideline-style engine** — SRS rotation with wall kicks, 3-corner T-spin detection,
  7-bag randomizer, hold.
- **Full reachable-placement search** — BFS over moves finds every landing spot,
  including tucks and spin slots (not just hard drops).
- **Beam search** — multi-piece lookahead with hold and transposition pruning.
- **Tunable evaluation** — linear feature weights, plus an optional non-linear MLP
  residual (`score = linear + MLP`). Same JSON format shared between Python and Rust.
- **Genetic-algorithm tuner** — evolves the weights via parallel self-play, solo or
  versus. Neuroevolution of the MLP is supported (`--hidden N`).
- **Versus mode** — two bots play simultaneously, line clears send garbage to the
  opponent with offset/cancel and top-out.
- **TBP support** — JSON-over-stdio so the bot connects to TBP frontends/referees.
- **Replay viewer** — export a match and watch it in `viewer.html`.
- **Zero external dependencies in Rust** — builds anywhere, even under restrictive
  application-control policies (no `serde`/`rayon`/`rand` — a hand-rolled PRNG, JSON,
  and `std::thread` are used instead).

---

## Strength (measured)

Rust core, headless benchmarks:

| Mode | Config | Result |
|------|--------|--------|
| Solo (attack) | width 32, depth 5 | **APP 0.61**, ~96% line efficiency, 0 top-outs |
| Solo (deep-tuned) | width 24, depth 6 | **APP 0.90**, 50+ Perfect Clears / 1000 pieces |
| Versus champion | depth 6–8 | beats the shallow-tuned weights ~11–0 |

APP = *attack per piece* (garbage sent ÷ pieces), the key versus metric. Strong human
players sit around 0.6–1.0; top bots like Cold Clear around ~0.8 sustained. The deep
solo number (0.90) is inflated by no-opponent Perfect-Clear looping — under real
garbage pressure it's lower, but it's genuinely strong play.

---

## Quickstart

Run everything from the repo root.

### Rust core (recommended — ~25× faster than CPython)

```bash
cd core-rs
cargo build --release
cd ..
BIN=core-rs/target/release/tetris-core      # add .exe on Windows
```

```bash
# Benchmark the strongest weights
$BIN bench --weights weights/champion-vs.json --games 5 --pieces 300 --width 32 --depth 6

# Watch a versus match result (deep champion vs balanced)
$BIN vs --p0 weights/champion-vs.json --p1 weights/balanced.json --games 11 --depth 6 --preview 8

# Export a replay, then open viewer.html and load replay.json
$BIN vs-replay --p0 weights/champion-vs.json --p1 weights/balanced.json --out replay.json --depth 6

# Tune your own weights (solo); add --hidden 8 for a non-linear MLP
$BIN tune --init weights/champion-vs.json --pop 30 --gens 40 --width 16 --depth 6 --out my.json

# Train weights by winning versus matches against an opponent
$BIN vs-tune --opponent weights/champion-vs.json --init weights/champion-vs.json \
      --pop 24 --gens 25 --width 14 --depth 6 --out my-vs.json

# Speak TBP (for a TBP frontend / referee)
$BIN tbp --weights weights/champion-vs.json
```

### Python (reference implementation + visualizer)

```bash
python benchmark.py --games 5 --pieces 300 --preset attack   # measure strength
python benchmark.py --weights weights/champion-vs.json        # use tuned weights
python tune.py --pop 24 --gens 20                             # genetic tuner
python tests/test_engine.py                                   # run tests

pip install pygame
python play_ai.py --weights weights/champion-vs.json          # watch it play
```

---

## Weights

Pre-tuned weights live in `weights/` (plain JSON, shared by Python and Rust):

| File | What it is |
|------|------------|
| `weights/champion-vs.json` | Strongest overall — versus-trained, deep search |
| `weights/solo-attack.json` | Aggressive solo play (Perfect-Clear heavy, APP 0.90) |
| `weights/balanced.json`    | Calmer, survival-leaning weights |

Linear weights are a flat object of named fields. MLP weights are
`{"hidden": N, "params": [...]}`. The loaders auto-detect the format.

---

## How it works

1. **Placement generation** (`moves`) — BFS over left/right/soft-drop/rotate(+kicks)
   yields every legal lock position; reaching one via a rotation flags a possible spin.
2. **Evaluation** (`eval`) — board features (holes, height, bumpiness, row/column
   transitions, wells, Tetris-readiness) × weights, plus immediate line/spin/B2B/combo
   rewards. Optional MLP residual adds non-linearity.
3. **Beam search** (`ai`) — expand current + hold over several plies, keep the best
   `width` boards each ply, play the first move of the best line, re-search next piece.
4. **Versus** (`vs`) — both boards step together; attack offsets incoming garbage then
   buries the opponent. The GA's fitness is match performance, so weights are optimized
   to *win battles*, not just clear lines solo.

---

## What we learned (the honest version)

- **Pure-Python beam search plateaued** at APP ~0.60. Porting the hot loop to Rust gave
  ~25× and made **deep-search re-tuning** feasible — that broke the plateau (APP 0.90).
  Lesson: an evaluation is only as good as the search depth it was tuned for.
- **Versus training** (optimizing for match wins) produced genuinely stronger, more
  robust weights than solo APP.
- **Non-linear evaluation** (a small MLP trained by neuroevolution) came out roughly
  *even* with the linear model — for this feature set, the bottleneck isn't the eval's
  linearity. The remaining levers are a better **search algorithm** (MCTS, à la Cold
  Clear) and **richer features** (spin-pattern detection).

---

## Build requirements

- **Python** 3.10+ (core + benchmark + tuner use only the standard library; `pygame`
  is optional, for the visualizer).
- **Rust** via [rustup](https://rustup.rs). On Windows the GNU toolchain self-contains
  its linker (no Visual Studio / admin needed):
  ```bash
  rustup default stable-x86_64-pc-windows-gnu
  ```
  The crate has **no external dependencies**, so it builds even under strict
  application-control policies.

---

## Project layout

```
tetris-ai/
├── tetris/            # Python engine, AI, game, renderer
├── play_ai.py         # pygame visualizer
├── benchmark.py       # headless strength benchmark
├── tune.py            # genetic-algorithm tuner (Python)
├── tests/             # engine + AI tests
├── core-rs/           # Rust high-speed core
│   └── src/           # engine, eval (linear+MLP), ai, game, vs, tbp, json, main
├── weights/           # pre-tuned weights (JSON, shared by both)
└── viewer.html        # replay viewer (load a replay.json)
```

---

## Roadmap

- MCTS / best-first search (Cold Clear–style) for deeper, adaptive lookahead.
- Spin-pattern and opener (PCO) features.
- Deterministic tie-breaking (the beam currently breaks ties via hash order).
- A trained value network with a faster inference path.

## License

MIT — see [LICENSE](LICENSE).
