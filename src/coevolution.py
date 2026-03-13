"""Competitive 1v1 coevolutionary loop (population plays against itself).

Strategy: (μ+λ) with elitism, same as evolution.py, but fitness is measured
by playing each individual against COEVO_N_OPPONENTS random opponents from the
current population using the OneVsOneEnv.  Both cars share the same network
architecture; the orange car receives a y-axis-mirrored observation so the
same genome can control both sides symmetrically.

Usage::

    from src.coevolution import run_coevolution
    population, stats = run_coevolution()
"""

from __future__ import annotations

import copy
import time
from typing import List, Tuple

import numpy as np

import src.genome  # noqa: F401  – registers DEAP FitnessMax / Individual types
from src.config import (
    COEVO_N_OPPONENTS,
    CROSSOVER_PROB,
    LAMBDA_,
    MU,
    MUTATION_SIGMA,
    N_GENERATIONS,
    POPULATION_SIZE,
    RANDOM_SEED,
    TOURNAMENT_SIZE,
)
from src.environment import OneVsOneEnv
from src.fitness import compute_fitness
from src.genome import create_individual, crossover, individual_to_genome, mutate
from src.network import genome_to_network


# ---------------------------------------------------------------------------
# Single-individual coevolutionary evaluation
# ---------------------------------------------------------------------------


def evaluate_coevo(
    individual,
    opponents: List,
    n_opponents: int,
    env: OneVsOneEnv,
    rng: np.random.Generator,
    fitness_weights: dict | None = None,
) -> Tuple[float]:
    """Evaluate one individual by playing as blue against n_opponents.

    The individual always plays as the blue car (attacker toward +y).
    Each opponent plays as the orange car with a y-mirrored observation.
    Fitness is averaged over all games played.

    Args:
        individual: DEAP Individual to evaluate.
        opponents: Pool of individuals to sample opponents from.  Must be
                   non-empty; if fewer than n_opponents are available all are
                   used.
        n_opponents: Number of opponents to sample from the pool.
        env: OneVsOneEnv instance (reused across calls).
        rng: numpy random Generator for opponent sampling.
        fitness_weights: Optional dict with keys ``w_proximity``, ``w_touch``,
            ``w_ball_vel``, ``w_goal`` to override default config weights.

    Returns:
        Single-element tuple containing the scalar fitness value.
    """
    pool_size = len(opponents)
    sample_size = min(n_opponents, pool_size)
    if sample_size == 0:
        # No opponents available (degenerate case): return zero fitness
        return (0.0,)

    idxs = rng.choice(pool_size, size=sample_size, replace=False)
    sampled = [opponents[int(i)] for i in idxs]

    ind_genome = individual_to_genome(individual)
    ind_network = genome_to_network(ind_genome)
    weights = fitness_weights or {}

    total_fitness = 0.0
    for opp in sampled:
        opp_genome = individual_to_genome(opp)
        opp_network = genome_to_network(opp_genome)
        blue_stats, _ = env.run_episode(ind_network, opp_network)
        total_fitness += compute_fitness(blue_stats, **weights)

    return (total_fitness / sample_size,)


# ---------------------------------------------------------------------------
# Tournament selection helper (identical to evolution.py)
# ---------------------------------------------------------------------------


def _tournament_select(
    population: List,
    k: int,
    tournsize: int,
    rng: np.random.Generator,
) -> List:
    """Return k individuals chosen by tournament selection (with deep copies)."""
    chosen = []
    pop_size = len(population)
    for _ in range(k):
        competitors = rng.choice(pop_size, size=tournsize, replace=False)
        winner_idx = int(max(competitors, key=lambda i: population[i].fitness.values[0]))
        chosen.append(copy.deepcopy(population[winner_idx]))
    return chosen


# ---------------------------------------------------------------------------
# Main coevolutionary loop
# ---------------------------------------------------------------------------


def run_coevolution(
    mutation_sigma: float = MUTATION_SIGMA,
    n_generations: int = N_GENERATIONS,
    population_size: int = POPULATION_SIZE,
    mu: int | None = None,
    lambda_: int | None = None,
    n_opponents: int = COEVO_N_OPPONENTS,
    fitness_weights: dict | None = None,
) -> Tuple[List, List[dict]]:
    """Run the full (μ+λ) coevolutionary loop and return results.

    Each individual's fitness is computed by playing as the blue car against
    n_opponents randomly-sampled opponents from the current population using
    OneVsOneEnv.  Orange opponents use the same genome with a y-mirrored
    observation.  The evolutionary operators (elitism, tournament selection,
    crossover, mutation) are identical to run_evolution().

    Progress is printed to stdout: generation, best fitness, average fitness,
    worst fitness, and wall-clock time per generation.

    Args:
        mutation_sigma: Gaussian mutation std dev.  Defaults to MUTATION_SIGMA.
        n_generations: Number of generations.  Defaults to N_GENERATIONS.
        population_size: Total population size.  Defaults to POPULATION_SIZE.
        mu: Number of elites kept each generation.  Defaults to
            population_size // 2.
        lambda_: Number of offspring per generation.  Defaults to
                 population_size - mu.
        n_opponents: Opponents per individual per evaluation.  Defaults to
                     COEVO_N_OPPONENTS (3).
        fitness_weights: Optional dict to override default compute_fitness
            weights (keys: ``w_proximity``, ``w_touch``, ``w_ball_vel``,
            ``w_goal``).

    Returns:
        Tuple of:
          population: Final list of DEAP Individuals (sorted best-first).
          stats: List of dicts with keys ``generation``, ``best``, ``avg``,
                 ``worst``, one entry per generation.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    env = OneVsOneEnv()

    if mu is None:
        mu = population_size // 2
    if lambda_ is None:
        lambda_ = population_size - mu

    # ------------------------------------------------------------------
    # Initialise and evaluate the starting population
    # ------------------------------------------------------------------
    population: List = [create_individual(rng) for _ in range(population_size)]

    for i, ind in enumerate(population):
        # Opponents = everyone else in the initial population
        opponents = [p for j, p in enumerate(population) if j != i]
        ind.fitness.values = evaluate_coevo(
            ind, opponents, n_opponents, env, rng, fitness_weights
        )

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
            [p1] = _tournament_select(population, 1, TOURNAMENT_SIZE, rng)
            [p2] = _tournament_select(population, 1, TOURNAMENT_SIZE, rng)

            if rng.random() < CROSSOVER_PROB:
                p1, p2 = crossover(p1, p2, rng)

            (p1,) = mutate(p1, rng, sigma=mutation_sigma)
            offspring.append(p1)

        offspring = offspring[:lambda_]

        # --- Evaluate offspring against the current population pool ---
        # Pool grows as offspring are evaluated so later offspring can
        # also face newly-evaluated individuals.
        eval_pool = list(population)
        for ind in offspring:
            ind.fitness.values = evaluate_coevo(
                ind, eval_pool, n_opponents, env, rng, fitness_weights
            )
            eval_pool.append(ind)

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

    population.sort(key=lambda ind: ind.fitness.values[0], reverse=True)
    return population, stats
