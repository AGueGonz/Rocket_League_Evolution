"""Entry point for NEAT-style topology-evolving evolution.

Runs the (μ+λ) loop with variable network topology, starting from a small
hidden layer and allowing neurons to be added or removed each generation.

Usage::

    python run_neat.py [--generations N] [--hidden H] [--population P]
                       [--layers H1 H2 ...]

Examples::

    # Default: 50 generations, hidden=16
    python run_neat.py

    # 100 generations, starting with 32 hidden neurons
    python run_neat.py --generations 100 --hidden 32

    # Start with a deep network [20, 32, 32, 8]
    python run_neat.py --generations 50 --layers 32 32

Results are saved under experiments/runs/:
  neat_<timestamp>_stats.json   — per-generation stats + final architecture histogram
  neat_<timestamp>_best.npz     — best genome weights + layer_sizes
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.config import INPUT_SIZE, N_GENERATIONS, NEAT_INITIAL_HIDDEN, OUTPUT_SIZE, POPULATION_SIZE
from src.genome import individual_to_genome, save_neat_genome
from src.neat_evolution import run_neat_evolution

RUNS_DIR = Path("experiments/runs")


def main() -> None:
    """Parse CLI args and run NEAT evolution."""
    parser = argparse.ArgumentParser(
        description="Run NEAT-style topology-evolving neuroevolution."
    )
    parser.add_argument(
        "--generations", type=int, default=N_GENERATIONS,
        help=f"Number of generations (default: {N_GENERATIONS}).",
    )
    parser.add_argument(
        "--hidden", type=int, default=NEAT_INITIAL_HIDDEN,
        help=f"Initial hidden layer size (default: {NEAT_INITIAL_HIDDEN}). "
             "Ignored if --layers is provided.",
    )
    parser.add_argument(
        "--population", type=int, default=POPULATION_SIZE,
        help=f"Population size (default: {POPULATION_SIZE}).",
    )
    parser.add_argument(
        "--layers", type=int, nargs="+", default=None,
        metavar="H",
        help="Hidden layer sizes for the starting architecture, e.g. --layers 32 32 "
             "gives [20, 32, 32, 8].  Overrides --hidden.",
    )
    args = parser.parse_args()

    # Build initial layer_sizes
    if args.layers is not None:
        layer_sizes = [INPUT_SIZE] + args.layers + [OUTPUT_SIZE]
    else:
        layer_sizes = None  # let run_neat_evolution use initial_hidden

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"NEAT Evolution — {args.generations} generations, "
          f"pop={args.population}, "
          f"start_arch={layer_sizes or [INPUT_SIZE, args.hidden, OUTPUT_SIZE]}")

    population, stats = run_neat_evolution(
        initial_hidden=args.hidden,
        n_generations=args.generations,
        population_size=args.population,
        layer_sizes=layer_sizes,
    )

    # Build architecture histogram from final population
    from collections import Counter
    arch_counter: Counter = Counter()
    for ind in population:
        arch = tuple(getattr(ind, "layer_sizes", []))
        arch_counter[arch] += 1
    arch_histogram = {str(list(k)): v for k, v in arch_counter.most_common()}

    # Save stats JSON
    stats_path = RUNS_DIR / f"neat_{timestamp}_stats.json"
    stats_data = {
        "timestamp": timestamp,
        "n_generations": args.generations,
        "population_size": args.population,
        "initial_arch": layer_sizes or [INPUT_SIZE, args.hidden, OUTPUT_SIZE],
        "final_arch_histogram": arch_histogram,
        "final_best_fitness": stats[-1]["best"] if stats else None,
        "generations": stats,
    }
    with open(stats_path, "w") as f:
        json.dump(stats_data, f, indent=2)
    print(f"\nStats saved → {stats_path}")

    # Save best genome
    best_ind = population[0]
    best_genome = individual_to_genome(best_ind)
    best_arch = getattr(best_ind, "layer_sizes", [INPUT_SIZE, args.hidden, OUTPUT_SIZE])
    genome_path = RUNS_DIR / f"neat_{timestamp}_best"
    save_neat_genome(best_genome, best_arch, genome_path)
    print(f"Best genome saved → {genome_path}.npz  (arch={best_arch})")

    # Print final summary
    print(f"\nBest fitness: {best_ind.fitness.values[0]:.3f}")
    print(f"Best architecture: {best_arch}")
    print(f"\nFinal architecture distribution:")
    for arch_str, count in arch_histogram.items():
        print(f"  {arch_str}: {count}")


if __name__ == "__main__":
    main()
