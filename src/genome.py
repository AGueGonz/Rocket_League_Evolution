"""Genome utilities: DEAP Individual creation, mutation, and crossover.

A genome is a DEAP Individual (list subclass) of GENOME_SIZE floats
representing the flattened weight vector of the neural network.

DEAP type setup (FitnessMax, Individual) is performed at import time.
Callers should import this module before creating any DEAP toolbox.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from deap import base, creator

from src.config import (
    GENOME_SIZE,
    INPUT_SIZE,
    MUTATION_INDPB,
    MUTATION_SIGMA,
    NEAT_MAX_HIDDEN,
    NEAT_MIN_HIDDEN,
    NEAT_TOPOLOGY_ADD_PROB,
    NEAT_TOPOLOGY_REMOVE_PROB,
    OUTPUT_SIZE,
)

# ---------------------------------------------------------------------------
# DEAP type registration (run once at import time)
# ---------------------------------------------------------------------------

# Guard against re-registration when the module is reloaded (e.g. in tests).
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))

if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_individual(rng: np.random.Generator) -> "creator.Individual":
    """Create a random Individual with weights sampled from N(0, 1).

    Args:
        rng: numpy random Generator (use ``np.random.default_rng``).

    Returns:
        DEAP Individual of length GENOME_SIZE with an invalid (unset) fitness.
    """
    weights = rng.standard_normal(GENOME_SIZE).tolist()
    return creator.Individual(weights)


def individual_to_genome(individual: "creator.Individual") -> np.ndarray:
    """Convert a DEAP Individual to a numpy genome vector.

    Args:
        individual: DEAP Individual (list of GENOME_SIZE floats).

    Returns:
        1-D numpy float64 array of shape (GENOME_SIZE,).
    """
    return np.array(individual, dtype=np.float64)


def mutate(
    individual: "creator.Individual",
    rng: np.random.Generator,
    sigma: float = MUTATION_SIGMA,
) -> tuple["creator.Individual"]:
    """Apply per-gene Gaussian mutation in-place.

    Each gene is perturbed with probability MUTATION_INDPB by adding
    noise drawn from N(0, sigma²). Fitness is invalidated.

    Args:
        individual: DEAP Individual to mutate (modified in-place).
        rng: numpy random Generator.
        sigma: Standard deviation of Gaussian noise. Defaults to MUTATION_SIGMA.

    Returns:
        Single-element tuple containing the mutated individual
        (matches DEAP operator convention).
    """
    mask = rng.random(len(individual)) < MUTATION_INDPB
    noise = rng.normal(0.0, sigma, len(individual))
    for i, (apply, delta) in enumerate(zip(mask, noise)):
        if apply:
            individual[i] += delta
    del individual.fitness.values  # mark fitness as stale
    return (individual,)


def genome_to_individual(genome: np.ndarray) -> "creator.Individual":
    """Convert a numpy genome array back to a DEAP Individual.

    Args:
        genome: 1-D numpy float64 array of shape (GENOME_SIZE,).

    Returns:
        DEAP Individual with an invalid (unset) fitness.
    """
    return creator.Individual(genome.tolist())


def save_genome(genome: np.ndarray, path: Union[Path, str]) -> Path:
    """Save a genome weight array to disk as a .npy file.

    Args:
        genome: 1-D numpy float64 array of shape (GENOME_SIZE,).
        path: Destination file path (will be created including parent dirs).

    Returns:
        The resolved Path where the genome was saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, genome)
    return path


def load_genome(path: Union[Path, str]) -> np.ndarray:
    """Load a genome weight array from a .npy file.

    Args:
        path: Path to a .npy genome file previously saved by ``save_genome``.

    Returns:
        1-D numpy float64 array of shape (GENOME_SIZE,).

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the loaded array has the wrong shape.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Genome file not found: {path}")
    genome = np.load(path).astype(np.float64)
    if genome.shape != (GENOME_SIZE,):
        raise ValueError(
            f"Expected genome shape ({GENOME_SIZE},), got {genome.shape}"
        )
    return genome


# ---------------------------------------------------------------------------
# Topology-aware (NEAT-style) genome utilities
# ---------------------------------------------------------------------------


def create_individual_for_arch(
    rng: np.random.Generator,
    layer_sizes: list[int],
) -> "creator.Individual":
    """Create a random Individual for a specific network architecture.

    The returned Individual has a ``layer_sizes`` attribute storing the
    architecture so that topology mutations and evaluation can reconstruct
    the correct ``FlexibleNeuralNetwork``.

    Args:
        rng: numpy random Generator.
        layer_sizes: List of layer widths including input and output,
            e.g. ``[20, 32, 8]``.

    Returns:
        DEAP Individual with ``layer_sizes`` attribute and invalid fitness.
    """
    from src.network import genome_size_for_arch

    size = genome_size_for_arch(layer_sizes)
    weights = rng.standard_normal(size).tolist()
    ind = creator.Individual(weights)
    ind.layer_sizes = list(layer_sizes)
    return ind


def add_neuron_to_genome(
    genome_list: list[float],
    layer_sizes: list[int],
    hidden_layer_idx: int,
    rng: np.random.Generator,
) -> tuple[list[float], list[int]]:
    """Add one neuron to a hidden layer, returning a new genome and layer_sizes.

    New incoming weights are sampled from N(0, 0.1); the new bias is 0; new
    outgoing weights are sampled from N(0, 0.1).

    Args:
        genome_list: Flat list of current genome weights.
        layer_sizes: Current architecture, e.g. ``[20, 32, 8]``.
        hidden_layer_idx: 0-based index of the hidden layer to grow (0 = first
            hidden layer, i.e. ``layer_sizes[1]``).
        rng: numpy random Generator.

    Returns:
        Tuple of (new_genome_list, new_layer_sizes).
    """
    genome = np.array(genome_list, dtype=np.float64)
    n_layers = len(layer_sizes)

    # Unpack weight matrices
    weights, biases, offset = [], [], 0
    for i in range(n_layers - 1):
        rows, cols = layer_sizes[i], layer_sizes[i + 1]
        W = genome[offset : offset + rows * cols].reshape(rows, cols).copy()
        offset += rows * cols
        b = genome[offset : offset + cols].copy()
        offset += cols
        weights.append(W)
        biases.append(b)

    # layer_sizes index for the targeted hidden layer is hidden_layer_idx + 1
    # weights index for the incoming weights to that hidden layer is hidden_layer_idx
    li = hidden_layer_idx  # index into weights/biases lists

    # Grow incoming weight matrix: add one column (one new input→hidden connection)
    new_col = rng.normal(0.0, 0.1, (layer_sizes[li], 1))
    weights[li] = np.hstack([weights[li], new_col])
    biases[li] = np.append(biases[li], 0.0)

    # Grow outgoing weight matrix: add one row (one new hidden→output connection)
    new_row = rng.normal(0.0, 0.1, (1, layer_sizes[li + 2]))
    weights[li + 1] = np.vstack([weights[li + 1], new_row])

    new_layer_sizes = list(layer_sizes)
    new_layer_sizes[li + 1] += 1

    # Pack back to flat list
    new_genome: list[float] = []
    for W, b in zip(weights, biases):
        new_genome.extend(W.flatten().tolist())
        new_genome.extend(b.tolist())

    return new_genome, new_layer_sizes


def remove_neuron_from_genome(
    genome_list: list[float],
    layer_sizes: list[int],
    hidden_layer_idx: int,
) -> tuple[list[float], list[int]]:
    """Remove the last neuron from a hidden layer.

    Args:
        genome_list: Flat list of current genome weights.
        layer_sizes: Current architecture, e.g. ``[20, 32, 8]``.
        hidden_layer_idx: 0-based index of the hidden layer to shrink.

    Returns:
        Tuple of (new_genome_list, new_layer_sizes).
    """
    genome = np.array(genome_list, dtype=np.float64)
    n_layers = len(layer_sizes)

    weights, biases, offset = [], [], 0
    for i in range(n_layers - 1):
        rows, cols = layer_sizes[i], layer_sizes[i + 1]
        W = genome[offset : offset + rows * cols].reshape(rows, cols).copy()
        offset += rows * cols
        b = genome[offset : offset + cols].copy()
        offset += cols
        weights.append(W)
        biases.append(b)

    li = hidden_layer_idx

    # Remove last column of incoming weight matrix and last bias
    weights[li] = weights[li][:, :-1]
    biases[li] = biases[li][:-1]

    # Remove last row of outgoing weight matrix
    weights[li + 1] = weights[li + 1][:-1, :]

    new_layer_sizes = list(layer_sizes)
    new_layer_sizes[li + 1] -= 1

    new_genome: list[float] = []
    for W, b in zip(weights, biases):
        new_genome.extend(W.flatten().tolist())
        new_genome.extend(b.tolist())

    return new_genome, new_layer_sizes


def topology_mutate(
    individual: "creator.Individual",
    rng: np.random.Generator,
    add_prob: float = NEAT_TOPOLOGY_ADD_PROB,
    remove_prob: float = NEAT_TOPOLOGY_REMOVE_PROB,
    min_hidden: int = NEAT_MIN_HIDDEN,
    max_hidden: int = NEAT_MAX_HIDDEN,
) -> tuple["creator.Individual"]:
    """Mutate network topology by adding or removing one hidden neuron.

    A random hidden layer is selected; then with probability ``add_prob`` a
    neuron is added, or with probability ``remove_prob`` a neuron is removed.
    The genome list and ``layer_sizes`` attribute are updated in-place if a
    structural change occurs.  Fitness is invalidated on any change.

    The Individual must have a ``layer_sizes`` attribute (set by
    ``create_individual_for_arch``).  If the attribute is absent, a single
    hidden layer of size HIDDEN_SIZE is assumed (backward-compatible).

    Args:
        individual: Topology-aware DEAP Individual.
        rng: numpy random Generator.
        add_prob: Per-call probability of adding one neuron.
        remove_prob: Per-call probability of removing one neuron.
        min_hidden: Minimum allowed neurons per hidden layer.
        max_hidden: Maximum allowed neurons per hidden layer.

    Returns:
        Single-element tuple containing the (possibly modified) individual.
    """
    from src.config import HIDDEN_SIZE
    from src.network import genome_size_for_arch  # noqa: F401 (import confirms consistency)

    layer_sizes: list[int] = list(
        getattr(individual, "layer_sizes", [INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE])
    )

    # Hidden layers are indices 1 .. len-2 in layer_sizes
    n_hidden_layers = len(layer_sizes) - 2
    if n_hidden_layers == 0:
        return (individual,)

    # Pick a random hidden layer to potentially modify
    li = int(rng.integers(0, n_hidden_layers))  # 0-based hidden layer index
    h = layer_sizes[li + 1]

    r = rng.random()
    if r < add_prob and h < max_hidden:
        new_genome, new_ls = add_neuron_to_genome(list(individual), layer_sizes, li, rng)
        individual[:] = new_genome
        individual.layer_sizes = new_ls
        del individual.fitness.values
    elif r < add_prob + remove_prob and h > min_hidden:
        new_genome, new_ls = remove_neuron_from_genome(list(individual), layer_sizes, li)
        individual[:] = new_genome
        individual.layer_sizes = new_ls
        del individual.fitness.values

    return (individual,)


def save_neat_genome(
    genome: np.ndarray,
    layer_sizes: list[int],
    path: Union[Path, str],
) -> Path:
    """Save a NEAT genome (weights + architecture) to a .npz file.

    Args:
        genome: 1-D numpy float64 array of genome weights.
        layer_sizes: Architecture list, e.g. ``[20, 32, 8]``.
        path: Destination file path (a ``.npz`` extension is appended if
            not already present).

    Returns:
        The resolved Path where the genome was saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, weights=genome, layer_sizes=np.array(layer_sizes, dtype=np.int64))
    # np.savez adds .npz automatically if not present
    actual = path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")
    return actual


def load_neat_genome(path: Union[Path, str]) -> tuple[np.ndarray, list[int]]:
    """Load a NEAT genome from a .npz file saved by ``save_neat_genome``.

    Args:
        path: Path to a ``.npz`` file.

    Returns:
        Tuple of (weights array, layer_sizes list).

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    # np.load handles .npz extension automatically
    candidates = [path, path.with_suffix(".npz")]
    for p in candidates:
        if p.exists():
            data = np.load(p)
            weights = data["weights"].astype(np.float64)
            layer_sizes = data["layer_sizes"].tolist()
            return weights, layer_sizes
    raise FileNotFoundError(f"NEAT genome file not found: {path}")


def crossover(
    ind1: "creator.Individual",
    ind2: "creator.Individual",
    rng: np.random.Generator,
) -> tuple["creator.Individual", "creator.Individual"]:
    """Apply two-point crossover in-place.

    Two distinct cut points are chosen uniformly; the segment between
    them is swapped between the two individuals. Fitness is invalidated
    on both offspring.

    Args:
        ind1: First parent Individual (modified in-place).
        ind2: Second parent Individual (modified in-place).
        rng: numpy random Generator.

    Returns:
        Two-element tuple of the modified individuals
        (matches DEAP operator convention).
    """
    size = len(ind1)
    pt1, pt2 = sorted(rng.choice(size + 1, size=2, replace=False).tolist())
    # Swap the slice between the two cut points
    ind1[pt1:pt2], ind2[pt1:pt2] = ind2[pt1:pt2], ind1[pt1:pt2]
    del ind1.fitness.values
    del ind2.fitness.values
    return ind1, ind2
