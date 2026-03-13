"""Tests for src/genome.py."""

import numpy as np
import pytest

from src.config import GENOME_SIZE
from src.genome import (
    create_individual,
    crossover,
    individual_to_genome,
    mutate,
)

RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# create_individual
# ---------------------------------------------------------------------------


def test_create_individual_length() -> None:
    ind = create_individual(RNG)
    assert len(ind) == GENOME_SIZE


def test_create_individual_fitness_invalid() -> None:
    """Freshly created individual should have no fitness set."""
    ind = create_individual(RNG)
    assert not ind.fitness.valid


def test_create_individual_values_are_floats() -> None:
    ind = create_individual(RNG)
    assert all(isinstance(g, float) for g in ind)


def test_create_individual_unique() -> None:
    """Two calls should produce different genomes (probabilistically)."""
    ind1 = create_individual(RNG)
    ind2 = create_individual(RNG)
    assert ind1 != ind2


# ---------------------------------------------------------------------------
# individual_to_genome
# ---------------------------------------------------------------------------


def test_individual_to_genome_shape() -> None:
    ind = create_individual(RNG)
    genome = individual_to_genome(ind)
    assert genome.shape == (GENOME_SIZE,)


def test_individual_to_genome_dtype() -> None:
    ind = create_individual(RNG)
    genome = individual_to_genome(ind)
    assert genome.dtype == np.float64


def test_individual_to_genome_values_match() -> None:
    ind = create_individual(RNG)
    genome = individual_to_genome(ind)
    np.testing.assert_array_equal(genome, np.array(ind, dtype=np.float64))


# ---------------------------------------------------------------------------
# mutate
# ---------------------------------------------------------------------------


def test_mutate_returns_tuple() -> None:
    ind = create_individual(RNG)
    result = mutate(ind, RNG)
    assert isinstance(result, tuple) and len(result) == 1


def test_mutate_returns_same_object() -> None:
    ind = create_individual(RNG)
    (mutated,) = mutate(ind, RNG)
    assert mutated is ind  # in-place


def test_mutate_length_unchanged() -> None:
    ind = create_individual(RNG)
    mutate(ind, RNG)
    assert len(ind) == GENOME_SIZE


def test_mutate_invalidates_fitness() -> None:
    ind = create_individual(RNG)
    ind.fitness.values = (1.0,)
    assert ind.fitness.valid
    mutate(ind, RNG)
    assert not ind.fitness.valid


def test_mutate_changes_some_genes() -> None:
    """With sigma=0.3 and indpb=0.05, some genes should change over 1000 calls."""
    rng = np.random.default_rng(0)
    ind = create_individual(rng)
    original = list(ind)
    mutate(ind, rng)
    assert ind != original  # extremely unlikely to be unchanged


# ---------------------------------------------------------------------------
# crossover
# ---------------------------------------------------------------------------


def test_crossover_returns_two_tuple() -> None:
    ind1 = create_individual(RNG)
    ind2 = create_individual(RNG)
    result = crossover(ind1, ind2, RNG)
    assert isinstance(result, tuple) and len(result) == 2


def test_crossover_returns_same_objects() -> None:
    ind1 = create_individual(RNG)
    ind2 = create_individual(RNG)
    out1, out2 = crossover(ind1, ind2, RNG)
    assert out1 is ind1 and out2 is ind2


def test_crossover_lengths_unchanged() -> None:
    ind1 = create_individual(RNG)
    ind2 = create_individual(RNG)
    crossover(ind1, ind2, RNG)
    assert len(ind1) == GENOME_SIZE
    assert len(ind2) == GENOME_SIZE


def test_crossover_invalidates_fitness() -> None:
    ind1 = create_individual(RNG)
    ind2 = create_individual(RNG)
    ind1.fitness.values = (1.0,)
    ind2.fitness.values = (2.0,)
    crossover(ind1, ind2, RNG)
    assert not ind1.fitness.valid
    assert not ind2.fitness.valid


def test_crossover_genes_are_from_parents() -> None:
    """Every gene in an offspring must come from one of the two parents."""
    rng = np.random.default_rng(7)
    ind1 = create_individual(rng)
    ind2 = create_individual(rng)
    orig1 = list(ind1)
    orig2 = list(ind2)
    crossover(ind1, ind2, rng)
    for g, (p1, p2) in zip(ind1, zip(orig1, orig2)):
        assert g == p1 or g == p2
    for g, (p1, p2) in zip(ind2, zip(orig1, orig2)):
        assert g == p1 or g == p2


def test_crossover_is_complementary() -> None:
    """Where ind1 took from parent2, ind2 kept parent2's gene, and vice-versa."""
    rng = np.random.default_rng(99)
    ind1 = create_individual(rng)
    ind2 = create_individual(rng)
    orig1 = list(ind1)
    orig2 = list(ind2)
    crossover(ind1, ind2, rng)
    for i in range(GENOME_SIZE):
        # After crossover each position: one child has orig1[i], other has orig2[i]
        pair = {ind1[i], ind2[i]}
        assert orig1[i] in pair and orig2[i] in pair
