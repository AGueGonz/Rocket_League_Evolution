"""Entry point: run the full evolutionary loop and save results.

Usage::

    python run_evolution.py

Results are written to experiments/runs/ as:
  - <name>_<timestamp>.json    – structured experiment log (metadata + per-gen stats)
  - best_genome_<timestamp>.npy – best individual's weights
"""

from __future__ import annotations

import time
from pathlib import Path

from src.config import (
    CROSSOVER_PROB,
    LAMBDA_,
    MU,
    MUTATION_SIGMA,
    N_GENERATIONS,
    POPULATION_SIZE,
    TOURNAMENT_SIZE,
    W_BALL_VEL,
    W_GOAL,
    W_PROXIMITY,
    W_TOUCH,
)
from src.evolution import run_evolution
from src.genome import individual_to_genome, save_genome
from src.logger import ExperimentLogger


def main() -> None:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    runs_dir = Path("experiments/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("Starting evolution...")
    print(f"Results will be saved to {runs_dir}/")
    print()

    # Build config dict for the logger
    run_config = {
        "population_size": POPULATION_SIZE,
        "n_generations": N_GENERATIONS,
        "mu": MU,
        "lambda_": LAMBDA_,
        "mutation_sigma": MUTATION_SIGMA,
        "crossover_prob": CROSSOVER_PROB,
        "tournament_size": TOURNAMENT_SIZE,
        "fitness_weights": {
            "w_proximity": W_PROXIMITY,
            "w_touch": W_TOUCH,
            "w_ball_vel": W_BALL_VEL,
            "w_goal": W_GOAL,
        },
    }

    logger = ExperimentLogger(
        experiment_name="baseline_run",
        config=run_config,
        runs_dir=runs_dir,
    )

    population, stats = run_evolution()

    # Log all generations
    for s in stats:
        logger.log_generation(s["generation"], s["best"], s["avg"], s["worst"])

    # ------------------------------------------------------------------
    # Verify fitness improved
    # ------------------------------------------------------------------
    first_gen_best = stats[0]["best"]
    last_gen_best = stats[-1]["best"]
    improved = last_gen_best > first_gen_best
    print()
    print("=" * 52)
    print(f"Gen  1 best fitness : {first_gen_best:.3f}")
    print(f"Gen {len(stats):>2} best fitness : {last_gen_best:.3f}")
    print(f"Fitness improved    : {improved}")
    print("=" * 52)

    # ------------------------------------------------------------------
    # Save best genome to .npy
    # ------------------------------------------------------------------
    best_genome = individual_to_genome(population[0])
    genome_path = runs_dir / f"best_genome_{timestamp}.npy"
    save_genome(best_genome, genome_path)
    print(f"Best genome saved → {genome_path}")
    print(f"Best fitness: {population[0].fitness.values[0]:.3f}")

    # ------------------------------------------------------------------
    # Save structured experiment log to JSON
    # ------------------------------------------------------------------
    log_path = logger.save(
        best_fitness=population[0].fitness.values[0],
        best_genome_path=genome_path,
    )
    print(f"Experiment log saved → {log_path}")


if __name__ == "__main__":
    main()
