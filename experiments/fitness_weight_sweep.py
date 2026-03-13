"""Fitness weight ratio sweep experiment.

Compares five fitness weight configurations to understand how different
reward shaping strategies affect learning speed and final performance.

Weight configs tested:
  baseline      – default config weights (W_PROXIMITY=1, W_TOUCH=5, W_BALL_VEL=2, W_GOAL=10)
  goal_heavy    – extreme emphasis on scoring (W_GOAL=100)
  touch_heavy   – encourage frequent ball contact (W_TOUCH=20)
  proximity_heavy – reward approaching the ball (W_PROXIMITY=5)
  balanced      – all weights equal to 1

Because absolute fitness values are incomparable across configs (different
scales), the comparison plot shows each config's learning curve normalised to
its own gen-1 value.  Raw fitness curves are shown in a second panel set.

Usage::

    python -m experiments.fitness_weight_sweep [--generations N] [--save out.png]

Options:
    --generations N  Number of generations per run (default: 50).
    --save PATH      Save the comparison plot to PATH instead of showing it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np

from src.evolution import run_evolution
from src.genome import individual_to_genome

# ---------------------------------------------------------------------------
# Weight configurations to sweep
# ---------------------------------------------------------------------------


class WeightConfig(NamedTuple):
    """One fitness weight configuration."""

    label: str
    w_proximity: float
    w_touch: float
    w_ball_vel: float
    w_goal: float

    def as_dict(self) -> dict:
        """Return the config as a kwargs dict for compute_fitness / run_evolution."""
        return {
            "w_proximity": self.w_proximity,
            "w_touch": self.w_touch,
            "w_ball_vel": self.w_ball_vel,
            "w_goal": self.w_goal,
        }


WEIGHT_CONFIGS: list[WeightConfig] = [
    WeightConfig("baseline",        w_proximity=1.0, w_touch=5.0,  w_ball_vel=2.0, w_goal=10.0),
    WeightConfig("goal_heavy",      w_proximity=0.5, w_touch=2.0,  w_ball_vel=1.0, w_goal=100.0),
    WeightConfig("touch_heavy",     w_proximity=1.0, w_touch=20.0, w_ball_vel=2.0, w_goal=10.0),
    WeightConfig("proximity_heavy", w_proximity=5.0, w_touch=5.0,  w_ball_vel=2.0, w_goal=10.0),
    WeightConfig("balanced",        w_proximity=1.0, w_touch=1.0,  w_ball_vel=1.0, w_goal=1.0),
]

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


# ---------------------------------------------------------------------------
# Sweep runner
# ---------------------------------------------------------------------------


def run_sweep(n_generations: int, runs_dir: Path) -> dict:
    """Run evolution for each weight config and return collected results.

    Args:
        n_generations: Number of generations for each run.
        runs_dir: Directory to save per-run stats JSON files.

    Returns:
        Dict mapping config label (str) → list of per-generation stat dicts.
    """
    results: dict = {}

    for cfg in WEIGHT_CONFIGS:
        print()
        print(f"{'=' * 60}")
        print(f"  Running config: {cfg.label}")
        print(
            f"  prox={cfg.w_proximity}  touch={cfg.w_touch}"
            f"  vel={cfg.w_ball_vel}  goal={cfg.w_goal}"
        )
        print(f"  ({n_generations} generations)")
        print(f"{'=' * 60}")
        t0 = time.perf_counter()

        population, stats = run_evolution(
            n_generations=n_generations,
            fitness_weights=cfg.as_dict(),
        )

        elapsed = time.perf_counter() - t0
        best_final = population[0].fitness.values[0]
        print(
            f"\n  {cfg.label} done — best fitness: {best_final:.3f}  ({elapsed:.1f}s)"
        )

        # Save per-run JSON
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        stats_path = runs_dir / f"fitness_weight_sweep_{cfg.label}_{timestamp}.json"
        with open(stats_path, "w") as f:
            json.dump(
                {"config": cfg.label, "weights": cfg.as_dict(), "stats": stats},
                f,
                indent=2,
            )
        print(f"  Stats saved → {stats_path}")

        # Save best genome
        best_genome = individual_to_genome(population[0])
        genome_path = (
            runs_dir / f"fitness_weight_sweep_{cfg.label}_{timestamp}_best.npy"
        )
        np.save(genome_path, best_genome)
        print(f"  Best genome saved → {genome_path}")

        results[cfg.label] = stats

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_comparison(results: dict, save_path: str | None = None) -> None:
    """Plot raw and normalised best-fitness curves for all weight configs.

    Two rows of panels:
      Row 1 – raw best / avg fitness (each config uses its own scale).
      Row 2 – best fitness normalised to gen-1 value (cross-config comparison).

    Args:
        results: Dict mapping config label → list of per-generation stat dicts.
        save_path: If provided, save the figure here; otherwise show it.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Fitness Weight Ratio Sweep", fontsize=14)

    ax_raw_best, ax_raw_avg = axes[0]
    ax_norm_best, ax_norm_avg = axes[1]

    ax_raw_best.set_title("Raw Best Fitness per Generation")
    ax_raw_avg.set_title("Raw Avg Fitness per Generation")
    ax_norm_best.set_title("Normalised Best Fitness (÷ gen-1 best)")
    ax_norm_avg.set_title("Normalised Avg Fitness (÷ gen-1 avg)")

    for cfg, color in zip(WEIGHT_CONFIGS, COLORS):
        label = cfg.label
        if label not in results:
            continue
        stats = results[label]
        gens = [s["generation"] for s in stats]
        best = [s["best"] for s in stats]
        avg = [s["avg"] for s in stats]

        ax_raw_best.plot(gens, best, color=color, label=label, linewidth=2)
        ax_raw_avg.plot(gens, avg, color=color, label=label, linewidth=2)

        # Normalise: divide by gen-1 value (avoid div-by-zero)
        denom_best = best[0] if best[0] != 0.0 else 1.0
        denom_avg = avg[0] if avg[0] != 0.0 else 1.0
        ax_norm_best.plot(
            gens, [v / denom_best for v in best], color=color, label=label, linewidth=2
        )
        ax_norm_avg.plot(
            gens, [v / denom_avg for v in avg], color=color, label=label, linewidth=2
        )

    for ax in axes.flat:
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    ax_norm_best.axhline(1.0, color="grey", linestyle="--", linewidth=1, alpha=0.6)
    ax_norm_avg.axhline(1.0, color="grey", linestyle="--", linewidth=1, alpha=0.6)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved → {save_path}")
    else:
        plt.show()

    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------


def print_summary(results: dict) -> None:
    """Print a concise summary table comparing final best-fitness per config.

    Args:
        results: Dict mapping config label → list of per-generation stat dicts.
    """
    print()
    print("=" * 72)
    print(
        f"{'Config':<18}  {'Best Gen-1':>12}  {'Best Final':>12}"
        f"  {'Improvement':>12}  {'Norm Gain':>10}"
    )
    print("-" * 72)
    for cfg in WEIGHT_CONFIGS:
        label = cfg.label
        if label not in results:
            continue
        stats = results[label]
        first = stats[0]["best"]
        last = stats[-1]["best"]
        improvement = last - first
        norm_gain = (last / first) if first != 0.0 else float("inf")
        print(
            f"{label:<18}  {first:>12.1f}  {last:>12.1f}"
            f"  {improvement:>+12.1f}  {norm_gain:>10.2f}x"
        )
    print("=" * 72)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Fitness weight ratio sweep experiment")
    parser.add_argument(
        "--generations",
        type=int,
        default=50,
        help="Number of generations per weight-config run (default: 50)",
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

    labels = [cfg.label for cfg in WEIGHT_CONFIGS]
    print(f"Fitness weight sweep: configs = {labels}")
    print(f"Generations per run: {args.generations}")
    print(f"Results → {runs_dir}/")

    results = run_sweep(n_generations=args.generations, runs_dir=runs_dir)

    # Save combined results JSON for later analysis
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    combined_path = runs_dir / f"fitness_weight_sweep_combined_{timestamp}.json"
    with open(combined_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nCombined results saved → {combined_path}")

    print_summary(results)
    plot_comparison(results, save_path=args.save)


if __name__ == "__main__":
    main()
