"""Mutation rate sweep experiment: compare σ ∈ {0.1, 0.3, 0.5, 1.0}.

Runs the full (μ+λ) evolutionary loop for each sigma value, saves per-run
stats to JSON, and produces a side-by-side comparison plot.

Usage::

    python -m experiments.mutation_rate_sweep [--generations N] [--save out.png]

Options:
    --generations N  Number of generations per run (default: 50).
    --save PATH      Save the comparison plot to PATH instead of showing it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.evolution import run_evolution
from src.genome import individual_to_genome

# Sigma values to sweep
SIGMA_VALUES = [0.1, 0.3, 0.5, 1.0]
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]


def run_sweep(n_generations: int, runs_dir: Path) -> dict:
    """Run evolution for each sigma value and return collected results.

    Args:
        n_generations: Number of generations for each run.
        runs_dir: Directory to save per-run stats JSON files.

    Returns:
        Dict mapping sigma (float) → list of per-generation stat dicts.
    """
    results: dict = {}

    for sigma in SIGMA_VALUES:
        print()
        print(f"{'=' * 60}")
        print(f"  Running sigma = {sigma}  ({n_generations} generations)")
        print(f"{'=' * 60}")
        t0 = time.perf_counter()

        population, stats = run_evolution(
            mutation_sigma=sigma,
            n_generations=n_generations,
        )

        elapsed = time.perf_counter() - t0
        best_final = population[0].fitness.values[0]
        print(f"\n  sigma={sigma} done — best fitness: {best_final:.3f}  ({elapsed:.1f}s)")

        # Save per-run JSON
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        stats_path = runs_dir / f"mutation_sweep_sigma{sigma}_{timestamp}.json"
        with open(stats_path, "w") as f:
            json.dump({"sigma": sigma, "stats": stats}, f, indent=2)
        print(f"  Stats saved → {stats_path}")

        # Save best genome
        best_genome = individual_to_genome(population[0])
        genome_path = runs_dir / f"mutation_sweep_sigma{sigma}_{timestamp}_best.npy"
        np.save(genome_path, best_genome)
        print(f"  Best genome saved → {genome_path}")

        results[sigma] = stats

    return results


def plot_comparison(results: dict, save_path: str | None = None) -> None:
    """Plot best-fitness curves for all sigma values on a single figure.

    Args:
        results: Dict mapping sigma → list of per-generation stat dicts.
        save_path: If provided, save the figure here; otherwise show it.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Mutation Rate Sweep: σ ∈ {0.1, 0.3, 0.5, 1.0}", fontsize=14)

    ax_best, ax_avg = axes
    ax_best.set_title("Best Fitness per Generation")
    ax_avg.set_title("Avg Fitness per Generation")

    for sigma, color in zip(SIGMA_VALUES, COLORS):
        stats = results[sigma]
        gens = [s["generation"] for s in stats]
        best = [s["best"] for s in stats]
        avg = [s["avg"] for s in stats]
        label = f"σ={sigma}"
        ax_best.plot(gens, best, color=color, label=label, linewidth=2)
        ax_avg.plot(gens, avg, color=color, label=label, linewidth=2)

    for ax in axes:
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved → {save_path}")
    else:
        plt.show()

    plt.close(fig)


def print_summary(results: dict) -> None:
    """Print a concise summary table comparing final best-fitness per sigma.

    Args:
        results: Dict mapping sigma → list of per-generation stat dicts.
    """
    print()
    print("=" * 50)
    print(f"{'Sigma':>8}  {'Best Gen-1':>12}  {'Best Final':>12}  {'Improvement':>12}")
    print("-" * 50)
    for sigma in SIGMA_VALUES:
        stats = results[sigma]
        first = stats[0]["best"]
        last = stats[-1]["best"]
        improvement = last - first
        print(f"{sigma:>8.1f}  {first:>12.1f}  {last:>12.1f}  {improvement:>+12.1f}")
    print("=" * 50)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mutation rate sweep experiment")
    parser.add_argument(
        "--generations",
        type=int,
        default=50,
        help="Number of generations per sigma run (default: 50)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Save comparison plot to this path instead of showing it",
    )
    args = parser.parse_args()

    runs_dir = Path("experiments/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Mutation rate sweep: σ ∈ {SIGMA_VALUES}")
    print(f"Generations per run: {args.generations}")
    print(f"Results → {runs_dir}/")

    results = run_sweep(n_generations=args.generations, runs_dir=runs_dir)

    # Save combined results JSON for later analysis
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    combined_path = runs_dir / f"mutation_sweep_combined_{timestamp}.json"
    serialisable = {str(k): v for k, v in results.items()}
    with open(combined_path, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"\nCombined results saved → {combined_path}")

    print_summary(results)
    plot_comparison(results, save_path=args.save)


if __name__ == "__main__":
    main()
