"""Tests for FlexibleNeuralNetwork and NEAT-style topology evolution utilities."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.config import INPUT_SIZE, OUTPUT_SIZE
from src.genome import (
    add_neuron_to_genome,
    create_individual_for_arch,
    load_neat_genome,
    remove_neuron_from_genome,
    save_neat_genome,
    topology_mutate,
)
from src.network import FlexibleNeuralNetwork, genome_size_for_arch


RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# genome_size_for_arch
# ---------------------------------------------------------------------------


def test_genome_size_single_hidden() -> None:
    """Single hidden layer: (20×32 + 32) + (32×8 + 8) = 936."""
    assert genome_size_for_arch([20, 32, 8]) == 936


def test_genome_size_small_arch() -> None:
    # (20×16 + 16) + (16×8 + 8) = 336 + 136 = 472
    assert genome_size_for_arch([20, 16, 8]) == (20 * 16 + 16) + (16 * 8 + 8) == 472


def test_genome_size_deep_arch() -> None:
    """Two hidden layers [20, 32, 32, 8]."""
    expected = (20 * 32 + 32) + (32 * 32 + 32) + (32 * 8 + 8)
    assert genome_size_for_arch([20, 32, 32, 8]) == expected


def test_genome_size_raises_too_short() -> None:
    with pytest.raises(ValueError):
        genome_size_for_arch([20])


# ---------------------------------------------------------------------------
# FlexibleNeuralNetwork construction and forward pass
# ---------------------------------------------------------------------------


def test_flexible_nn_forward_shape() -> None:
    layer_sizes = [INPUT_SIZE, 32, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes))
    net = FlexibleNeuralNetwork(genome, layer_sizes)
    obs = RNG.standard_normal(INPUT_SIZE)
    out = net.forward(obs)
    assert out.shape == (OUTPUT_SIZE,)


def test_flexible_nn_output_range() -> None:
    layer_sizes = [INPUT_SIZE, 64, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes))
    net = FlexibleNeuralNetwork(genome, layer_sizes)
    for _ in range(50):
        obs = RNG.standard_normal(INPUT_SIZE)
        out = net.forward(obs)
        assert np.all(out >= -1.0) and np.all(out <= 1.0)


def test_flexible_nn_deep_forward_shape() -> None:
    layer_sizes = [INPUT_SIZE, 32, 32, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes))
    net = FlexibleNeuralNetwork(genome, layer_sizes)
    obs = RNG.standard_normal(INPUT_SIZE)
    out = net.forward(obs)
    assert out.shape == (OUTPUT_SIZE,)


def test_flexible_nn_wrong_genome_length_raises() -> None:
    layer_sizes = [INPUT_SIZE, 32, OUTPUT_SIZE]
    wrong_genome = np.zeros(genome_size_for_arch(layer_sizes) - 1)
    with pytest.raises(ValueError):
        FlexibleNeuralNetwork(wrong_genome, layer_sizes)


def test_flexible_nn_deterministic() -> None:
    layer_sizes = [INPUT_SIZE, 16, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes))
    obs = RNG.standard_normal(INPUT_SIZE)
    net = FlexibleNeuralNetwork(genome, layer_sizes)
    np.testing.assert_array_equal(net.forward(obs), net.forward(obs))


def test_flexible_nn_layer_sizes_property() -> None:
    layer_sizes = [INPUT_SIZE, 48, OUTPUT_SIZE]
    genome = np.zeros(genome_size_for_arch(layer_sizes))
    net = FlexibleNeuralNetwork(genome, layer_sizes)
    assert net.layer_sizes == layer_sizes


# ---------------------------------------------------------------------------
# create_individual_for_arch
# ---------------------------------------------------------------------------


def test_create_individual_for_arch_length() -> None:
    layer_sizes = [INPUT_SIZE, 32, OUTPUT_SIZE]
    ind = create_individual_for_arch(RNG, layer_sizes)
    assert len(ind) == genome_size_for_arch(layer_sizes)


def test_create_individual_for_arch_has_layer_sizes() -> None:
    layer_sizes = [INPUT_SIZE, 32, OUTPUT_SIZE]
    ind = create_individual_for_arch(RNG, layer_sizes)
    assert hasattr(ind, "layer_sizes")
    assert ind.layer_sizes == layer_sizes


def test_create_individual_for_arch_fitness_invalid() -> None:
    layer_sizes = [INPUT_SIZE, 32, OUTPUT_SIZE]
    ind = create_individual_for_arch(RNG, layer_sizes)
    assert not ind.fitness.valid


# ---------------------------------------------------------------------------
# add_neuron_to_genome
# ---------------------------------------------------------------------------


def test_add_neuron_increases_hidden_size() -> None:
    layer_sizes = [INPUT_SIZE, 16, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes)).tolist()
    new_genome, new_ls = add_neuron_to_genome(genome, layer_sizes, 0, RNG)
    assert new_ls == [INPUT_SIZE, 17, OUTPUT_SIZE]
    assert len(new_genome) == genome_size_for_arch(new_ls)


def test_add_neuron_network_still_works() -> None:
    layer_sizes = [INPUT_SIZE, 16, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes)).tolist()
    new_genome, new_ls = add_neuron_to_genome(genome, layer_sizes, 0, RNG)
    net = FlexibleNeuralNetwork(np.array(new_genome), new_ls)
    obs = RNG.standard_normal(INPUT_SIZE)
    out = net.forward(obs)
    assert out.shape == (OUTPUT_SIZE,)
    assert np.all(out >= -1.0) and np.all(out <= 1.0)


def test_add_neuron_deep_network() -> None:
    """Add neuron to second hidden layer of a deep network."""
    layer_sizes = [INPUT_SIZE, 32, 16, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes)).tolist()
    new_genome, new_ls = add_neuron_to_genome(genome, layer_sizes, 1, RNG)
    assert new_ls == [INPUT_SIZE, 32, 17, OUTPUT_SIZE]
    assert len(new_genome) == genome_size_for_arch(new_ls)


# ---------------------------------------------------------------------------
# remove_neuron_from_genome
# ---------------------------------------------------------------------------


def test_remove_neuron_decreases_hidden_size() -> None:
    layer_sizes = [INPUT_SIZE, 16, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes)).tolist()
    new_genome, new_ls = remove_neuron_from_genome(genome, layer_sizes, 0)
    assert new_ls == [INPUT_SIZE, 15, OUTPUT_SIZE]
    assert len(new_genome) == genome_size_for_arch(new_ls)


def test_remove_neuron_network_still_works() -> None:
    layer_sizes = [INPUT_SIZE, 16, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes)).tolist()
    new_genome, new_ls = remove_neuron_from_genome(genome, layer_sizes, 0)
    net = FlexibleNeuralNetwork(np.array(new_genome), new_ls)
    obs = RNG.standard_normal(INPUT_SIZE)
    out = net.forward(obs)
    assert out.shape == (OUTPUT_SIZE,)


def test_add_then_remove_correct_size() -> None:
    """Adding then removing a neuron should give the same genome size."""
    layer_sizes = [INPUT_SIZE, 20, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes)).tolist()
    g2, ls2 = add_neuron_to_genome(genome, layer_sizes, 0, RNG)
    g3, ls3 = remove_neuron_from_genome(g2, ls2, 0)
    assert ls3 == layer_sizes
    assert len(g3) == len(genome)


# ---------------------------------------------------------------------------
# topology_mutate
# ---------------------------------------------------------------------------


def test_topology_mutate_returns_individual() -> None:
    layer_sizes = [INPUT_SIZE, 16, OUTPUT_SIZE]
    ind = create_individual_for_arch(RNG, layer_sizes)
    result = topology_mutate(ind, RNG)
    assert isinstance(result, tuple) and len(result) == 1


def test_topology_mutate_layer_sizes_consistent() -> None:
    """After any number of topology mutations, genome length must match layer_sizes."""
    layer_sizes = [INPUT_SIZE, 16, OUTPUT_SIZE]
    ind = create_individual_for_arch(RNG, layer_sizes)
    rng = np.random.default_rng(7)
    for _ in range(200):
        (ind,) = topology_mutate(ind, rng, add_prob=0.3, remove_prob=0.2,
                                 min_hidden=4, max_hidden=32)
    assert len(ind) == genome_size_for_arch(ind.layer_sizes)


def test_topology_mutate_fitness_invalidated_on_change() -> None:
    """Fitness must be invalid after any change (add or remove)."""
    # Force add by using add_prob=1.0
    layer_sizes = [INPUT_SIZE, 8, OUTPUT_SIZE]
    ind = create_individual_for_arch(RNG, layer_sizes)
    ind.fitness.values = (42.0,)
    original_len = len(ind)
    rng = np.random.default_rng(99)
    # Run many times to hit the add branch at least once
    changed = False
    for _ in range(100):
        ind_copy = copy.deepcopy(ind)
        ind_copy.fitness.values = (42.0,)
        (ind_copy,) = topology_mutate(ind_copy, rng, add_prob=1.0, remove_prob=0.0,
                                      min_hidden=4, max_hidden=128)
        if len(ind_copy) != original_len:
            assert not ind_copy.fitness.valid
            changed = True
            break
    assert changed, "topology_mutate never changed genome size with add_prob=1.0"


def test_topology_mutate_no_op_within_bounds() -> None:
    """With prob=0, topology must never change."""
    layer_sizes = [INPUT_SIZE, 16, OUTPUT_SIZE]
    ind = create_individual_for_arch(RNG, layer_sizes)
    original_len = len(ind)
    rng = np.random.default_rng(5)
    for _ in range(100):
        (ind,) = topology_mutate(ind, rng, add_prob=0.0, remove_prob=0.0)
    assert len(ind) == original_len
    assert ind.layer_sizes == layer_sizes


# ---------------------------------------------------------------------------
# save_neat_genome / load_neat_genome
# ---------------------------------------------------------------------------


def test_save_load_neat_genome(tmp_path) -> None:
    layer_sizes = [INPUT_SIZE, 32, OUTPUT_SIZE]
    genome = RNG.standard_normal(genome_size_for_arch(layer_sizes))
    save_path = tmp_path / "test_neat_genome"
    save_neat_genome(genome, layer_sizes, save_path)

    loaded_genome, loaded_ls = load_neat_genome(save_path)
    np.testing.assert_array_almost_equal(genome, loaded_genome)
    assert loaded_ls == layer_sizes


def test_load_neat_genome_file_not_found(tmp_path) -> None:
    from src.genome import load_neat_genome as _load
    with pytest.raises(FileNotFoundError):
        _load(tmp_path / "nonexistent.npz")
