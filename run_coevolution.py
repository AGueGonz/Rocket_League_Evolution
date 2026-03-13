"""Entry point: run the 1v1 coevolutionary loop and save results.

Each individual is evaluated by playing as the blue car against
COEVO_N_OPPONENTS random opponents from the population in OneVsOneEnv.
Orange opponents use the same genome with a y-mirrored observation, allowing
the same network architecture to control both sides symmetrically.

Usage::

    python run_coevolution.py

Results are written to experiments/runs/ as:
  - coevo_<timestamp>.json        – structured experiment log
  - best_genome_coevo_<timestamp>.npy – best individual's weights
"""

from __future__ import annotations

import time
from pathlib import Path

from src.coevolution import run_coevolution
from src.config import (
    COEVO_N_OPPONENTS,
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
from src.genome import individual_to_genome, save_genome
from src.logger import ExperimentLogger


def main() -> None:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    runs_dir = Path("experiments/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("Starting 1v1 coevolution...")
    print(f"Results will be saved to {runs_dir}/")
    print()

    run_config = {
        "population_size": POPULATION_SIZE,
        "n_generations": N_GENERATIONS,
        "mu": MU,
        "lambda_": LAMBDA_,
        "mutation_sigma": MUTATION_SIGMA,
        "crossover_prob": CROSSOVER_PROB,
        "tournament_size": TOURNAMENT_SIZE,
        "n_opponents": COEVO_N_OPPONENTS,
        "fitness_weights": {
            "w_proximity": W_PROXIMITY,
            "w_touch": W_TOUCH,
            "w_ball_vel": W_BALL_VEL,
            "w_goal": W_GOAL,
        },
    }

    logger = ExperimentLogger(
        experiment_name="coevo_run",
        config=run_config,
        runs_dir=runs_dir,
    )

    population, stats = run_coevolution()

    for s in stats:
        logger.log_generation(s["generation"], s["best"], s["avg"], s["worst"])

    first_gen_best = stats[0]["best"]
    last_gen_best = stats[-1]["best"]
    improved = last_gen_best > first_gen_best
    print()
    print("=" * 52)
    print(f"Gen  1 best fitness : {first_gen_best:.3f}")
    print(f"Gen {len(stats):>2} best fitness : {last_gen_best:.3f}")
    print(f"Fitness improved    : {improved}")
    print("=" * 52)

    best_genome = individual_to_genome(population[0])
    genome_path = runs_dir / f"best_genome_coevo_{timestamp}.npy"
    save_genome(best_genome, genome_path)
    print(f"Best genome saved → {genome_path}")
    print(f"Best fitness: {population[0].fitness.values[0]:.3f}")

    log_path = logger.save(
        best_fitness=population[0].fitness.values[0],
        best_genome_path=genome_path,
    )
    print(f"Experiment log saved → {log_path}")


if __name__ == "__main__":
    main()
