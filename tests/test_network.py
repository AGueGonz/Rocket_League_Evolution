"""Tests for src/network.py."""

import numpy as np
import pytest

from src.config import GENOME_SIZE, INPUT_SIZE, OUTPUT_SIZE
from src.network import NeuralNetwork, genome_to_network, random_genome


RNG = np.random.default_rng(42)


def test_random_genome_shape() -> None:
    genome = random_genome(RNG)
    assert genome.shape == (GENOME_SIZE,)


def test_forward_output_shape() -> None:
    genome = random_genome(RNG)
    net = NeuralNetwork(genome)
    obs = RNG.standard_normal(INPUT_SIZE)
    output = net.forward(obs)
    assert output.shape == (OUTPUT_SIZE,)


def test_forward_output_range() -> None:
    """All outputs must be in [-1, 1] because of tanh."""
    genome = random_genome(RNG)
    net = NeuralNetwork(genome)
    for _ in range(100):
        obs = RNG.standard_normal(INPUT_SIZE)
        out = net.forward(obs)
        assert np.all(out >= -1.0) and np.all(out <= 1.0)


def test_wrong_genome_length_raises() -> None:
    with pytest.raises(ValueError):
        NeuralNetwork(np.zeros(GENOME_SIZE - 1))


def test_genome_to_network_convenience() -> None:
    genome = random_genome(RNG)
    net = genome_to_network(genome)
    assert isinstance(net, NeuralNetwork)


def test_deterministic_forward() -> None:
    """Same genome + same obs must produce the same output."""
    genome = random_genome(RNG)
    obs = RNG.standard_normal(INPUT_SIZE)
    net = NeuralNetwork(genome)
    out1 = net.forward(obs)
    out2 = net.forward(obs)
    np.testing.assert_array_equal(out1, out2)
