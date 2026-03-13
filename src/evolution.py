"""DEAP evolutionary loop tying genome, network, environment, and fitness together.

Strategy: (μ+λ) with elitism:
  - Elite MU individuals are carried forward unchanged each generation.
  - LAMBDA_ offspring are produced via tournament selection → crossover → mutation.
  - New population = elite MU + LAMBDA_ offspring (size stays POPULATION_SIZE).

Usage::

    from src.evolution import run_evolution
    population, stats = run_evolution()
"""

from __future__ import annotations

import copy
import time
from typing import List, Tuple

import numpy as np

import src.genome  # noqa: F401  – registers DEAP FitnessMax / Individual types
from src.config import (
    CROSSOVER_PROB,
    LAMBDA_,
    MU,
    MUTATION_SIGMA,
    N_GENERATIONS,
    POPULATION_SIZE,
    RANDOM_SEED,
    TOURNAMENT_SIZE,
)
from src.environment import make_env
from src.fitness import compute_fitness
from src.genome import create_individual, crossover, individual_to_genome, mutate
from src.network import genome_to_network


# ---------------------------------------------------------------------------
# Single-individual evaluation
# ---------------------------------------------------------------------------


def evaluate(individual, env, fitness_weights: dict | None = None) -> Tuple[float]:
    """Run one episode and return a DEAP-compatible fitness tuple.

    Args:
        individual: DEAP Individual (list of GENOME_SIZE floats).
        env: GoalScoringEnv instance (reused across calls).
        fitness_weights: Optional dict with keys ``w_proximity``, ``w_touch``,
            ``w_ball_vel``, ``w_goal`` to override default config weights.

    Returns:
        Single-element tuple containing the scalar fitness value.
    """
    genome = individual_to_genome(individual)
    network = genome_to_network(genome)
    episode_stats = env.run_episode(network)
    weights = fitness_weights or {}
    return (compute_fitness(episode_stats, **weights),)


# ---------------------------------------------------------------------------
# Tournament selection helper
# ---------------------------------------------------------------------------


def _tournament_select(
    population: List,
    k: int,
    tournsize: int,
    rng: np.random.Generator,
) -> List:
    """Return k individuals chosen by tournament selection (with deep copies).

    Args:
        population: Current population (list of DEAP Individuals with valid fitness).
        k: Number of individuals to select.
        tournsize: Number of competitors per tournament.
        rng: numpy random Generator.

    Returns:
        List of k deep-copied Individuals.
    """
    chosen = []
    pop_size = len(population)
    for _ in range(k):
        competitors = rng.choice(pop_size, size=tournsize, replace=False)
        winner_idx = int(max(competitors, key=lambda i: population[i].fitness.values[0]))
        chosen.append(copy.deepcopy(population[winner_idx]))
    return chosen


# ---------------------------------------------------------------------------
# Main evolutionary loop
# ---------------------------------------------------------------------------


def run_evolution(
    mutation_sigma: float = MUTATION_SIGMA,
    n_generations: int = N_GENERATIONS,
    population_size: int = POPULATION_SIZE,
    mu: int | None = None,
    lambda_: int | None = None,
    fitness_weights: dict | None = None,
) -> Tuple[List, List[dict]]:
    """Run the full (μ+λ) evolutionary loop and return results.

    Initialises a population of population_size random individuals, evaluates
    them, then iterates for n_generations generations.  Each generation:
      1. Keep the top mu individuals as elites (copied, not re-evaluated).
      2. Produce lambda_ offspring via tournament selection → crossover → mutation.
      3. Evaluate every offspring.
      4. New population = elite mu + lambda_ offspring.

    Progress is printed to stdout: generation, best fitness, average fitness,
    worst fitness, and wall-clock time for the generation.

    Args:
        mutation_sigma: Standard deviation for Gaussian mutation noise. Defaults
                        to MUTATION_SIGMA from config.
        n_generations: Number of generations to run. Defaults to N_GENERATIONS.
        population_size: Total number of individuals. Defaults to POPULATION_SIZE.
        mu: Number of elites kept each generation. Defaults to population_size // 2.
        lambda_: Number of offspring generated each generation. Defaults to
                 population_size - mu.
        fitness_weights: Optional dict with keys ``w_proximity``, ``w_touch``,
            ``w_ball_vel``, ``w_goal`` to override default config weights in
            compute_fitness(). Pass None to use the config defaults.

    Returns:
        Tuple of:
          population: Final list of DEAP Individuals (sorted best-first).
          stats: List of dicts with keys ``generation``, ``best``, ``avg``,
                 ``worst``, one entry per generation.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    env = make_env()

    # Derive mu/lambda_ from population_size if not explicitly provided
    if mu is None:
        mu = population_size // 2
    if lambda_ is None:
        lambda_ = population_size - mu

    # ------------------------------------------------------------------
    # Initialise and evaluate the starting population
    # ------------------------------------------------------------------
    population: List = [create_individual(rng) for _ in range(population_size)]
    for ind in population:
        ind.fitness.values = evaluate(ind, env, fitness_weights)

    # Print gen-0 summary
    fitnesses = [ind.fitness.values[0] for ind in population]
    print(
        f"{'Gen':>4}  {'Best':>10}  {'Avg':>10}  {'Worst':>10}  {'Time(s)':>8}"
    )
    print("-" * 52)
    print(
        f"{'0':>4}  {max(fitnesses):>10.3f}  "
        f"{sum(fitnesses)/len(fitnesses):>10.3f}  "
        f"{min(fitnesses):>10.3f}  {'init':>8}"
    )

    stats: List[dict] = []

    # ------------------------------------------------------------------
    # Generational loop
    # ------------------------------------------------------------------
    for gen in range(1, n_generations + 1):
        t_start = time.perf_counter()

        # --- Elitism: carry forward the top mu individuals unchanged ---
        population.sort(key=lambda ind: ind.fitness.values[0], reverse=True)
        elite = [copy.deepcopy(ind) for ind in population[:mu]]

        # --- Produce lambda_ offspring ---
        offspring: List = []
        while len(offspring) < lambda_:
            # Tournament-select two parents (already deep-copied)
            [p1] = _tournament_select(population, 1, TOURNAMENT_SIZE, rng)
            [p2] = _tournament_select(population, 1, TOURNAMENT_SIZE, rng)

            # Optional crossover (invalidates fitness on both children)
            if rng.random() < CROSSOVER_PROB:
                p1, p2 = crossover(p1, p2, rng)

            # Mutation (always applied; invalidates fitness)
            (p1,) = mutate(p1, rng, sigma=mutation_sigma)
            offspring.append(p1)

        # Trim to exactly lambda_ in case of off-by-one
        offspring = offspring[:lambda_]

        # --- Evaluate all new offspring ---
        for ind in offspring:
            ind.fitness.values = evaluate(ind, env, fitness_weights)

        # --- Form new population ---
        population = elite + offspring

        # --- Record and print stats ---
        fitnesses = [ind.fitness.values[0] for ind in population]
        best_fit = max(fitnesses)
        avg_fit = sum(fitnesses) / len(fitnesses)
        worst_fit = min(fitnesses)
        elapsed = time.perf_counter() - t_start

        stats.append(
            {
                "generation": gen,
                "best": best_fit,
                "avg": avg_fit,
                "worst": worst_fit,
            }
        )
        print(
            f"{gen:>4}  {best_fit:>10.3f}  {avg_fit:>10.3f}  "
            f"{worst_fit:>10.3f}  {elapsed:>8.2f}"
        )

    # Return population sorted best-first
    population.sort(key=lambda ind: ind.fitness.values[0], reverse=True)
    return population, stats
