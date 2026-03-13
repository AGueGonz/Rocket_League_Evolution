"""Feedforward neural network: obs → actions, driven purely by numpy.

Fixed-architecture network (NeuralNetwork):
  Genome layout (flat array, length GENOME_SIZE = 936):
    [W1 (640), b1 (32), W2 (256), b2 (8)]
    W1: INPUT_SIZE × HIDDEN_SIZE  (row-major)
    W2: HIDDEN_SIZE × OUTPUT_SIZE (row-major)

Variable-architecture network (FlexibleNeuralNetwork):
  Supports arbitrary hidden layer counts and sizes.
  Use genome_size_for_arch(layer_sizes) to compute the required genome length.
  layer_sizes is a list [input_size, h1, h2, ..., output_size].
"""

import numpy as np

from src.config import INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, GENOME_SIZE


class NeuralNetwork:
    """Single hidden-layer feedforward network parameterised by a flat genome."""

    def __init__(self, genome: np.ndarray) -> None:
        """Build weight matrices from a flat genome vector.

        Args:
            genome: 1-D numpy array of length GENOME_SIZE (936).

        Raises:
            ValueError: If genome length does not match GENOME_SIZE.
        """
        if len(genome) != GENOME_SIZE:
            raise ValueError(
                f"Genome length {len(genome)} != expected {GENOME_SIZE}"
            )

        # Slice boundaries
        w1_end = INPUT_SIZE * HIDDEN_SIZE
        b1_end = w1_end + HIDDEN_SIZE
        w2_end = b1_end + HIDDEN_SIZE * OUTPUT_SIZE
        # b2 occupies the remaining OUTPUT_SIZE values

        self._W1: np.ndarray = genome[:w1_end].reshape(INPUT_SIZE, HIDDEN_SIZE)
        self._b1: np.ndarray = genome[w1_end:b1_end]
        self._W2: np.ndarray = genome[b1_end:w2_end].reshape(HIDDEN_SIZE, OUTPUT_SIZE)
        self._b2: np.ndarray = genome[w2_end:]

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """Run a forward pass and return 8 action values in [-1, 1].

        Args:
            obs: 1-D numpy array of length INPUT_SIZE (20).

        Returns:
            1-D numpy array of length OUTPUT_SIZE (8), each in [-1, 1].
            Semantics: [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
        """
        hidden = np.maximum(0.0, obs @ self._W1 + self._b1)   # ReLU
        output = np.tanh(hidden @ self._W2 + self._b2)        # tanh → [-1, 1]
        return output


def genome_to_network(genome: np.ndarray) -> NeuralNetwork:
    """Convenience factory: wrap a flat genome in a NeuralNetwork.

    Args:
        genome: 1-D numpy array of length GENOME_SIZE.

    Returns:
        Constructed NeuralNetwork instance.
    """
    return NeuralNetwork(genome)


def random_genome(rng: np.random.Generator) -> np.ndarray:
    """Sample a random genome from a standard normal distribution.

    Args:
        rng: numpy random Generator (use ``np.random.default_rng``).

    Returns:
        1-D numpy array of shape (GENOME_SIZE,).
    """
    return rng.standard_normal(GENOME_SIZE)


# ---------------------------------------------------------------------------
# Variable-architecture network
# ---------------------------------------------------------------------------


def genome_size_for_arch(layer_sizes: list[int]) -> int:
    """Compute the total number of weights + biases for a given architecture.

    Args:
        layer_sizes: List of layer widths including input and output,
            e.g. ``[20, 32, 8]`` or ``[20, 64, 32, 8]``.

    Returns:
        Total parameter count (int).

    Raises:
        ValueError: If ``layer_sizes`` has fewer than 2 entries.
    """
    if len(layer_sizes) < 2:
        raise ValueError("layer_sizes must have at least 2 entries (input + output).")
    total = 0
    for i in range(len(layer_sizes) - 1):
        total += layer_sizes[i] * layer_sizes[i + 1] + layer_sizes[i + 1]
    return total


class FlexibleNeuralNetwork:
    """Multi-layer feedforward network with configurable hidden layer sizes.

    Uses ReLU activations for all hidden layers and tanh for the output layer,
    matching the convention of ``NeuralNetwork``.

    The genome is a flat array of all weights and biases concatenated in
    layer order: [W0, b0, W1, b1, ...] where Wi has shape
    (layer_sizes[i], layer_sizes[i+1]) in row-major order.
    """

    def __init__(self, genome: np.ndarray, layer_sizes: list[int]) -> None:
        """Build weight matrices from a flat genome and an architecture spec.

        Args:
            genome: 1-D numpy array of length ``genome_size_for_arch(layer_sizes)``.
            layer_sizes: List of layer widths including input and output,
                e.g. ``[20, 32, 8]`` or ``[20, 64, 32, 8]``.

        Raises:
            ValueError: If genome length does not match the architecture.
        """
        expected = genome_size_for_arch(layer_sizes)
        if len(genome) != expected:
            raise ValueError(
                f"Genome length {len(genome)} != expected {expected} "
                f"for architecture {layer_sizes}."
            )

        self._layer_sizes = list(layer_sizes)
        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []

        offset = 0
        for i in range(len(layer_sizes) - 1):
            rows, cols = layer_sizes[i], layer_sizes[i + 1]
            w_size = rows * cols
            W = genome[offset : offset + w_size].reshape(rows, cols)
            offset += w_size
            b = genome[offset : offset + cols].copy()
            offset += cols
            self._weights.append(W)
            self._biases.append(b)

    @property
    def layer_sizes(self) -> list[int]:
        """Architecture as a list of layer widths."""
        return list(self._layer_sizes)

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """Run a forward pass and return action values in [-1, 1].

        Args:
            obs: 1-D numpy array of length ``layer_sizes[0]``.

        Returns:
            1-D numpy array of length ``layer_sizes[-1]``, each in [-1, 1].
        """
        x = obs
        for i, (W, b) in enumerate(zip(self._weights, self._biases)):
            x = x @ W + b
            if i < len(self._weights) - 1:
                x = np.maximum(0.0, x)   # ReLU for hidden layers
            else:
                x = np.tanh(x)            # tanh for output layer
        return x
