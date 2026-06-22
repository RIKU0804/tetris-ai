"""Genetic-algorithm tuner for the evaluation weights.

This is the highest-leverage way to make the AI stronger: instead of
hand-tuning ~19 weights, evolve them against a self-play objective (attack +
survival). Fitness evaluation is embarrassingly parallel, so it runs across all
CPU cores.

    python tune.py                                  # quick demo (~minutes)
    python tune.py --pop 40 --gens 60 --games 6 --pieces 200 --width 16 --depth 4
    python benchmark.py --weights tuned.json --games 5 --pieces 300   # validate

Notes
-----
- Fitness uses a small, fixed set of seeds for stable comparison. To reduce
  overfitting, raise --games and re-run, then validate on different seeds via
  benchmark.py (which defaults to random seeds).
- Lower --width/--depth make tuning faster; the resulting weights still help at
  higher search settings.
"""

import argparse
import math
import random
from concurrent.futures import ProcessPoolExecutor

from tetris.evaluate import ATTACK, to_vector, from_vector, save_weights, load_weights
from tetris.selfplay import evaluate_weights


def _fitness_worker(task):
    vec, seeds, pieces, width, depth = task
    return evaluate_weights(from_vector(vec), seeds, pieces, width, depth)


def _tournament(scored, rng, k=3):
    """Pick the best of k random individuals. `scored` is [(fitness, vec), ...]."""
    return max(rng.sample(scored, k), key=lambda t: t[0])[1]


def _crossover(a, b, rng):
    """Uniform crossover with occasional arithmetic blend per gene."""
    child = []
    for ga, gb in zip(a, b):
        if rng.random() < 0.25:
            child.append((ga + gb) / 2.0)
        else:
            child.append(ga if rng.random() < 0.5 else gb)
    return child


def _mutate(vec, rng, rate, scale):
    """Gaussian mutation; step size scales with each gene's magnitude."""
    for i, v in enumerate(vec):
        if rng.random() < rate:
            sigma = abs(v) * scale + 0.3
            vec[i] = v + rng.gauss(0.0, sigma)
    return vec


def evolve(args):
    rng = random.Random(args.seed)
    # Warm-start from a previous tuned file when given, else from the ATTACK preset.
    base = to_vector(load_weights(args.init)) if args.init else to_vector(ATTACK)
    seeds = [args.seed + i for i in range(args.games)]

    # Seed the population from the ATTACK preset plus perturbed copies.
    pop = [base[:]]
    for _ in range(args.pop - 1):
        pop.append(_mutate(base[:], rng, rate=0.8, scale=0.4))

    best_vec, best_fit = base[:], -math.inf

    for gen in range(args.gens):
        tasks = [(ind, seeds, args.pieces, args.width, args.depth) for ind in pop]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            fits = list(ex.map(_fitness_worker, tasks))

        scored = sorted(zip(fits, pop), key=lambda t: t[0], reverse=True)
        gen_best_fit, gen_best_vec = scored[0]
        mean_fit = sum(fits) / len(fits)
        if gen_best_fit > best_fit:
            best_fit, best_vec = gen_best_fit, gen_best_vec[:]
            save_weights(from_vector(best_vec), args.out)
            flag = "  <- saved"
        else:
            flag = ""
        print(f"gen {gen + 1:>3}/{args.gens}: best {gen_best_fit:7.2f} | "
              f"mean {mean_fit:7.2f} | overall {best_fit:7.2f}{flag}")

        # Breed the next generation: elitism + tournament + crossover + mutation.
        elite = [vec for _, vec in scored[:args.elite]]
        next_pop = [vec[:] for vec in elite]
        while len(next_pop) < args.pop:
            parent_a = _tournament(scored, rng)
            parent_b = _tournament(scored, rng)
            child = _crossover(parent_a, parent_b, rng)
            _mutate(child, rng, args.mutate, args.scale)
            next_pop.append(child)
        pop = next_pop

    print("-" * 60)
    print(f"best fitness {best_fit:.2f}  ->  saved to {args.out}")
    print(f"validate with:  python benchmark.py --weights {args.out} --games 5 --pieces 300")


def main():
    import os

    ap = argparse.ArgumentParser(description="Evolve evaluation weights.")
    ap.add_argument("--pop", type=int, default=16, help="population size")
    ap.add_argument("--gens", type=int, default=8, help="generations")
    ap.add_argument("--games", type=int, default=3, help="games per fitness eval")
    ap.add_argument("--pieces", type=int, default=80, help="piece cap per game")
    ap.add_argument("--width", type=int, default=10, help="beam width during tuning")
    ap.add_argument("--depth", type=int, default=3, help="lookahead during tuning")
    ap.add_argument("--elite", type=int, default=3, help="elites carried over")
    ap.add_argument("--mutate", type=float, default=0.25, help="per-gene mutation rate")
    ap.add_argument("--scale", type=float, default=0.25, help="mutation step scale")
    ap.add_argument("--seed", type=int, default=1, help="base RNG / game seed")
    ap.add_argument("--init", default=None,
                    help="warm-start from a weights JSON (default: ATTACK preset)")
    ap.add_argument("--out", default="tuned.json", help="output weights file")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    evolve(args)


if __name__ == "__main__":
    main()
