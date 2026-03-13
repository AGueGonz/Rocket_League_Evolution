"""Network architecture sweep experiment.

Compares several fixed network architectures (varying hidden-layer depth and
width) over N generations using the standard (μ+λ) loop.  All other
hyperparameters are held constant.

Architectures tested
--------------------
- small:   [20, 16, 8]          —  360 params
- default: [20, 32, 8]          —  936 params  (baseline)
- medium:  [20, 64, 8]          — 1864 params
- large:   [20, 128, 8]         — 3720 params
- deep:    [20, 32, 32, 8]      — 1288 params

Usage::

    python -m experiments.network_architecture_sweep [--generations N] [--save out.png]
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

import src.genome  # noqa: F401 – registers DEAP types
from src.config import (
    CROSSOVER_PROB,
    INPUT_SIZE,
    LAMBDA_,
    MU,
    MUTATION_SIGMA,
    OUTPUT_SIZE,
    POPULATION_SIZE,
    RANDOM_SEED,
    TOURNAMENT_SIZE,
)
from src.environment import make_env
from src.fitness import compute_fitness
from src.genome import (
    create_individual_for_arch,
    crossover,
    individual_to_genome,
    mutate,
    save_neat_genome,
)
from src.network import FlexibleNeuralNetwork


# ---------------------------------------------------------------------------
# Architectures to compare
# ---------------------------------------------------------------------------

ARCHITECTURES: dict[str, list[int]] = {
    "small":   [INPUT_SIZE, 16, OUTPUT_SIZE],
    "default": [INPUT_SIZE, 32, OUTPUT_SIZE],
    "medium":  [INPUT_SIZE, 64, OUTPUT_SIZE],
    "large":   [INPUT_SIZE, 128, OUTPUT_SIZE],
    "deep":    [INPUT_SIZE, 32, 32, OUTPUT_SIZE],
}

RUNS_DIR = Path(__file__).parent / "runs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _evaluate(individual, env) -> Tuple[float]:
    """Evaluate an individual using its FlexibleNeuralNetwork."""
    genome = individual_to_genome(individual)
    layer_sizes = getattr(individual, "layer_sizes", [INPUT_SIZE, 32, OUTPUT_SIZE])
    network = FlexibleNeuralNetwork(genome, layer_sizes)
    stats = env.run_episode(network)
    return (compute_fitness(stats),)


def _tournament_select(population: List, tournsize: int, rng: np.random.Generator) -> object:
    """Return one deep-copied individual from tournament selection."""
    pop_size = len(population)
    competitors = rng.choice(pop_size, size=tournsize, replace=False)
    winner_idx = int(max(competitors, key=lambda i: population[i].fitness.values[0]))
    return copy.deepcopy(population[winner_idx])


def run_arch(
    name: str,
    layer_sizes: list[int],
    n_generations: int,
    population_size: int = POPULATION_SIZE,
) -> dict:
    """Run one evolutionary experiment for a given architecture.

    Args:
        name: Human-readable name for this architecture.
        layer_sizes: Architecture to use.
        n_generations: Number of generations.
        population_size: Population size.

    Returns:
        Dict with keys ``name``, ``layer_sizes``, ``params``, ``generations``,
        ``final_best``, ``duration_s``.
    """
    from src.network import genome_size_for_arch

    mu = population_size // 2
    lambda_ = population_size - mu
    rng = np.random.default_rng(RANDOM_SEED)
    env = make_env()

    n_params = genome_size_for_arch(layer_sizes)
    print(f"\n=== {name}  arch={layer_sizes}  params={n_params} ===")

    population: List = [
        create_individual_for_arch(rng, layer_sizes) for _ in range(population_size)
    ]
    for ind in population:
        ind.fitness.values = _evaluate(ind, env)

    fitnesses = [ind.fitness.values[0] for ind in population]
    print(f"  Gen 0 — best={max(fitnesses):.1f}  avg={sum(fitnesses)/len(fitnesses):.1f}")

    gen_stats: list[dict] = []
    t0 = time.perf_counter()

    for gen in range(1, n_generations + 1):
        population.sort(key=lambda ind: ind.fitness.values[0], reverse=True)
        elite = [copy.deepcopy(ind) for ind in population[:mu]]

        offspring: List = []
        while len(offspring) < lambda_:
            p1 = _tournament_select(population, TOURNAMENT_SIZE, rng)
            p2 = _tournament_select(population, TOURNAMENT_SIZE, rng)
            if rng.random() < CROSSOVER_PROB:
                p1, p2 = crossover(p1, p2, rng)
            (p1,) = mutate(p1, rng, sigma=MUTATION_SIGMA)
            offspring.append(p1)

        offspring = offspring[:lambda_]
        for ind in offspring:
            ind.fitness.values = _evaluate(ind, env)

        population = elite + offspring
        fitnesses = [ind.fitness.values[0] for ind in population]
        best_fit = max(fitnesses)
        avg_fit = sum(fitnesses) / len(fitnesses)
        gen_stats.append({"generation": gen, "best": best_fit, "avg": avg_fit})

        if gen % 10 == 0 or gen == n_generations:
            print(f"  Gen {gen:>3} — best={best_fit:.1f}  avg={avg_fit:.1f}")

    duration = time.perf_counter() - t0

    # Save best genome
    population.sort(key=lambda ind: ind.fitness.values[0], reverse=True)
    best_ind = population[0]
    best_genome = individual_to_genome(best_ind)
    save_path = RUNS_DIR / f"arch_sweep_{name}_best"
    save_neat_genome(best_genome, layer_sizes, save_path)
    print(f"  Best genome saved → {save_path}.npz")

    return {
        "name": name,
        "layer_sizes": layer_sizes,
        "params": n_params,
        "generations": gen_stats,
        "final_best": gen_stats[-1]["best"] if gen_stats else 0.0,
        "duration_s": duration,
    }


# ---------------------------------------------------------------------------
# Comparison plot
# ---------------------------------------------------------------------------


def plot_arch_comparison(results: list[dict], save_path: str | None = None) -> None:
    """Plot best fitness over generations for each architecture.

    Args:
        results: List of result dicts from ``run_arch``.
        save_path: If given, save the figure to this path instead of showing it.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for res in results:
        gens = [g["generation"] for g in res["generations"]]
        bests = [g["best"] for g in res["generations"]]
        label = f"{res['name']} ({res['params']} params)"
        ax.plot(gens, bests, label=label, linewidth=1.8)

    ax.set_xlabel("Generation")
    ax.set_ylabel("Best Fitness")
    ax.set_title("Network Architecture Sweep — Best Fitness per Generation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Plot saved → {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the architecture sweep from the command line."""
    parser = argparse.ArgumentParser(
        description="Compare different network architectures over N generations."
    )
    parser.add_argument(
        "--generations", type=int, default=20,
        help="Number of generations per architecture (default: 20).",
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="Save comparison plot to this path instead of displaying it.",
    )
    args = parser.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    for name, arch in ARCHITECTURES.items():
        result = run_arch(name, arch, n_generations=args.generations)
        all_results.append(result)

    # Save combined JSON
    combined_path = RUNS_DIR / "arch_sweep_combined.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nCombined results saved → {combined_path}")

    # Summary table
    print("\n=== Architecture Sweep Summary ===")
    print(f"{'Name':<10} {'Arch':<20} {'Params':>7} {'Final Best':>12} {'Time(s)':>9}")
    print("-" * 64)
    for r in all_results:
        arch_str = str(r["layer_sizes"])
        print(
            f"{r['name']:<10} {arch_str:<20} {r['params']:>7} "
            f"{r['final_best']:>12.1f} {r['duration_s']:>9.1f}"
        )

    plot_arch_comparison(all_results, save_path=args.save)


if __name__ == "__main__":
    main()
