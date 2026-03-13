"""NEAT-style evolutionary loop with variable network topology.

Extends the standard (μ+λ) evolution from ``evolution.py`` with:
  - Variable-size hidden layers per individual (``layer_sizes`` attribute).
  - Topology mutations: add or remove one hidden neuron per call.
  - Architecture-aware crossover: two-point crossover is only applied when
    both parents share the same ``layer_sizes``; otherwise only weight
    mutation is used.
  - Mixed-architecture populations are fully supported.

Usage::

    from src.neat_evolution import run_neat_evolution
    population, stats = run_neat_evolution()
"""

from __future__ import annotations

import copy
import time
from typing import List, Tuple

import numpy as np

import src.genome  # noqa: F401  – registers DEAP FitnessMax / Individual types
from src.config import (
    CROSSOVER_PROB,
    INPUT_SIZE,
    LAMBDA_,
    MU,
    MUTATION_SIGMA,
    N_GENERATIONS,
    NEAT_INITIAL_HIDDEN,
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
    topology_mutate,
)
from src.network import FlexibleNeuralNetwork


# ---------------------------------------------------------------------------
# Single-individual evaluation (NEAT-aware)
# ---------------------------------------------------------------------------


def evaluate_neat(
    individual,
    env,
    fitness_weights: dict | None = None,
) -> Tuple[float]:
    """Run one episode with a FlexibleNeuralNetwork and return a fitness tuple.

    Args:
        individual: Topology-aware DEAP Individual with ``layer_sizes`` attribute.
        env: GoalScoringEnv instance (reused across calls).
        fitness_weights: Optional dict with keys ``w_proximity``, ``w_touch``,
            ``w_ball_vel``, ``w_goal`` to override default config weights.

    Returns:
        Single-element tuple containing the scalar fitness value.
    """
    from src.config import HIDDEN_SIZE

    genome = individual_to_genome(individual)
    layer_sizes = getattr(individual, "layer_sizes", [INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE])
    network = FlexibleNeuralNetwork(genome, layer_sizes)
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
    """Return k individuals chosen by tournament selection (deep copies).

    Args:
        population: Current population with valid fitness values.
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
        winner_idx = int(
            max(competitors, key=lambda i: population[i].fitness.values[0])
        )
        chosen.append(copy.deepcopy(population[winner_idx]))
    return chosen


# ---------------------------------------------------------------------------
# NEAT evolutionary loop
# ---------------------------------------------------------------------------


def run_neat_evolution(
    initial_hidden: int = NEAT_INITIAL_HIDDEN,
    mutation_sigma: float = MUTATION_SIGMA,
    n_generations: int = N_GENERATIONS,
    population_size: int = POPULATION_SIZE,
    mu: int | None = None,
    lambda_: int | None = None,
    fitness_weights: dict | None = None,
    layer_sizes: list[int] | None = None,
) -> Tuple[List, List[dict]]:
    """Run the NEAT-style (μ+λ) evolutionary loop and return results.

    All individuals start with architecture ``[INPUT_SIZE, initial_hidden,
    OUTPUT_SIZE]`` (or ``layer_sizes`` if provided).  Each generation applies
    weight mutation plus a low-probability topology mutation (add/remove
    hidden neuron); crossover is only applied between individuals that share
    the same architecture.

    Progress is printed to stdout: generation, best fitness, average fitness,
    worst fitness, dominant architecture, and wall-clock time.

    Args:
        initial_hidden: Number of hidden neurons in the starting architecture.
            Ignored if ``layer_sizes`` is provided.
        mutation_sigma: Standard deviation for Gaussian weight mutation noise.
        n_generations: Number of generations to run.
        population_size: Total population size.
        mu: Number of elites kept each generation (defaults to pop // 2).
        lambda_: Number of offspring per generation (defaults to pop - mu).
        fitness_weights: Optional fitness weight overrides (see ``compute_fitness``).
        layer_sizes: Explicit starting architecture, e.g. ``[20, 64, 32, 8]``.
            If provided, overrides ``initial_hidden``.

    Returns:
        Tuple of:
          population: Final list of DEAP Individuals sorted best-first.
          stats: List of dicts with keys ``generation``, ``best``, ``avg``,
                 ``worst``, ``dominant_arch``, one entry per generation.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    env = make_env()

    if mu is None:
        mu = population_size // 2
    if lambda_ is None:
        lambda_ = population_size - mu

    if layer_sizes is None:
        layer_sizes = [INPUT_SIZE, initial_hidden, OUTPUT_SIZE]

    # ------------------------------------------------------------------
    # Initialise and evaluate the starting population
    # ------------------------------------------------------------------
    population: List = [
        create_individual_for_arch(rng, layer_sizes) for _ in range(population_size)
    ]
    for ind in population:
        ind.fitness.values = evaluate_neat(ind, env, fitness_weights)

    fitnesses = [ind.fitness.values[0] for ind in population]
    print(
        f"{'Gen':>4}  {'Best':>10}  {'Avg':>10}  {'Worst':>10}  "
        f"{'Dom.Arch':>16}  {'Time(s)':>8}"
    )
    print("-" * 68)
    dom_arch = _dominant_arch(population)
    print(
        f"{'0':>4}  {max(fitnesses):>10.3f}  "
        f"{sum(fitnesses)/len(fitnesses):>10.3f}  "
        f"{min(fitnesses):>10.3f}  {str(dom_arch):>16}  {'init':>8}"
    )

    stats: List[dict] = []

    # ------------------------------------------------------------------
    # Generational loop
    # ------------------------------------------------------------------
    for gen in range(1, n_generations + 1):
        t_start = time.perf_counter()

        # Elitism: carry forward top mu individuals unchanged
        population.sort(key=lambda ind: ind.fitness.values[0], reverse=True)
        elite = [copy.deepcopy(ind) for ind in population[:mu]]

        # Produce lambda_ offspring
        offspring: List = []
        while len(offspring) < lambda_:
            [p1] = _tournament_select(population, 1, TOURNAMENT_SIZE, rng)
            [p2] = _tournament_select(population, 1, TOURNAMENT_SIZE, rng)

            # Crossover only if architectures match
            p1_arch = getattr(p1, "layer_sizes", None)
            p2_arch = getattr(p2, "layer_sizes", None)
            if p1_arch == p2_arch and rng.random() < CROSSOVER_PROB:
                p1, p2 = crossover(p1, p2, rng)

            # Weight mutation
            (p1,) = mutate(p1, rng, sigma=mutation_sigma)

            # Topology mutation (low probability via config defaults)
            (p1,) = topology_mutate(p1, rng)

            offspring.append(p1)

        offspring = offspring[:lambda_]

        # Evaluate all offspring
        for ind in offspring:
            ind.fitness.values = evaluate_neat(ind, env, fitness_weights)

        population = elite + offspring

        # Record and print stats
        fitnesses = [ind.fitness.values[0] for ind in population]
        best_fit = max(fitnesses)
        avg_fit = sum(fitnesses) / len(fitnesses)
        worst_fit = min(fitnesses)
        dom_arch = _dominant_arch(population)
        elapsed = time.perf_counter() - t_start

        stats.append(
            {
                "generation": gen,
                "best": best_fit,
                "avg": avg_fit,
                "worst": worst_fit,
                "dominant_arch": dom_arch,
            }
        )
        print(
            f"{gen:>4}  {best_fit:>10.3f}  {avg_fit:>10.3f}  "
            f"{worst_fit:>10.3f}  {str(dom_arch):>16}  {elapsed:>8.2f}"
        )

    population.sort(key=lambda ind: ind.fitness.values[0], reverse=True)
    return population, stats


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _dominant_arch(population: List) -> list[int]:
    """Return the most common ``layer_sizes`` in the population.

    Args:
        population: List of topology-aware DEAP Individuals.

    Returns:
        The most frequent architecture as a list of ints.
    """
    from collections import Counter

    counts: Counter = Counter()
    for ind in population:
        arch = tuple(getattr(ind, "layer_sizes", []))
        counts[arch] += 1
    most_common_arch = counts.most_common(1)[0][0]
    return list(most_common_arch)
