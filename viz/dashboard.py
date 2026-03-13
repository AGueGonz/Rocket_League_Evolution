"""Fitness-over-generations dashboard plot.

Usage::

    python -m viz.dashboard --stats experiments/runs/stats_<ts>.json
    python -m viz.dashboard --stats experiments/runs/stats_<ts>.json --save out.png

Or from Python::

    from viz.dashboard import visualize_stats
    visualize_stats("experiments/runs/stats_<ts>.json", save_path="out.png")
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_fitness_dashboard(
    stats: list[dict],
    title: str = "Fitness over Generations",
    save_path: str | Path | None = None,
) -> None:
    """Plot best, average, and worst fitness per generation.

    Args:
        stats: List of dicts, each with keys 'generation', 'best', 'avg', 'worst'.
        title: Plot title string.
        save_path: If provided, save the figure to this path; else show interactively.
    """
    generations = [s["generation"] for s in stats]
    best   = [s["best"]  for s in stats]
    avg    = [s["avg"]   for s in stats]
    worst  = [s["worst"] for s in stats]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    ax.plot(generations, best,  color="#00eeaa", linewidth=2.0, label="Best",    zorder=3)
    ax.plot(generations, avg,   color="#ffcc00", linewidth=1.5, label="Average", zorder=3)
    ax.plot(generations, worst, color="#ff5555", linewidth=1.0, label="Worst",   zorder=3, linestyle="--")

    # Shaded band between best and worst
    ax.fill_between(generations, worst, best, alpha=0.12, color="#ffffff", zorder=2)

    # Annotate peak best fitness
    peak_idx = int(np.argmax(best))
    peak_gen = generations[peak_idx]
    peak_val = best[peak_idx]
    ax.annotate(
        f"peak {peak_val:,.0f}",
        xy=(peak_gen, peak_val),
        xytext=(peak_gen + max(len(generations) * 0.03, 1), peak_val),
        color="#00eeaa",
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#00eeaa", lw=0.8),
    )

    ax.set_title(title, color="white", fontsize=13)
    ax.set_xlabel("Generation", color="white")
    ax.set_ylabel("Fitness", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#555577")

    ax.legend(facecolor="#333355", labelcolor="white", loc="upper left")
    ax.grid(True, color="#333355", linewidth=0.5, linestyle=":")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Dashboard saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)


def visualize_stats(
    stats_path: str | Path,
    save_path: str | Path | None = None,
) -> None:
    """Load a saved stats JSON file and plot the fitness dashboard.

    Args:
        stats_path: Path to a stats JSON file saved by run_evolution.py.
        save_path: If provided, save the figure here; else show interactively.
    """
    stats_path = Path(stats_path)
    with stats_path.open() as f:
        stats = json.load(f)
    print(f"Loaded {len(stats)} generations from {stats_path.name}")
    plot_fitness_dashboard(stats, title=f"Fitness Dashboard: {stats_path.name}", save_path=save_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot fitness over generations from a stats JSON.")
    parser.add_argument("--stats", required=True, help="Path to stats JSON file")
    parser.add_argument("--save", default=None, help="Output image path (e.g. dashboard.png)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    visualize_stats(args.stats, save_path=args.save)
