"""All hyperparameters in one place. Never hardcode these elsewhere."""

import math

# ---------------------------------------------------------------------------
# Network architecture
# ---------------------------------------------------------------------------
INPUT_SIZE: int = 20   # car pos(3) vel(3) ang_vel(3) euler(3), ball pos(3) vel(3) rel_pos(2)
HIDDEN_SIZE: int = 32
OUTPUT_SIZE: int = 8   # throttle, steer, pitch, yaw, roll, jump, boost, handbrake

# Genome length = total number of NN weights + biases
GENOME_SIZE: int = (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE +
                    HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE)  # = 936

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
TICK_SKIP: int = 8        # Action repeat (sim ticks per decision step)
MAX_STEPS: int = 500      # Max decision steps per episode (~13 s at 120 Hz / 8)
EPISODE_TIMEOUT: float = 20.0  # Hard timeout in seconds (safety fallback)

# ---------------------------------------------------------------------------
# Evolution  (μ+λ strategy)
# ---------------------------------------------------------------------------
POPULATION_SIZE: int = 10
N_GENERATIONS: int = 50
MU: int = 5               # Parents kept each generation
LAMBDA_: int = 5          # Offspring generated each generation (LAMBDA is a keyword)

# Selection
TOURNAMENT_SIZE: int = 3

# Mutation (Gaussian)
MUTATION_SIGMA: float = 0.3   # Standard deviation of Gaussian noise added per gene
MUTATION_INDPB: float = 0.05  # Per-gene probability of being mutated

# Crossover (two-point blend, applied before mutation)
CROSSOVER_PROB: float = 0.5   # Probability of crossover between two selected parents

# ---------------------------------------------------------------------------
# Fitness weights
# ---------------------------------------------------------------------------
# Layered fitness: F = w_prox * proximity + w_touch * touches
#                    + w_ball_vel * ball_vel_toward_goal + w_goal * goals
W_PROXIMITY: float = 1.0        # Reward for closing distance to ball (per step)
W_TOUCH: float = 5.0            # Reward per ball touch event
W_BALL_VEL: float = 2.0         # Reward for ball velocity component toward goal
W_GOAL: float = 10.0            # Reward for scoring a goal

# ---------------------------------------------------------------------------
# Randomized spawn ranges (used by RandomizedScenarioMutator)
# ---------------------------------------------------------------------------
CAR_SPAWN_X_RANGE: tuple[float, float] = (-3000.0, 3000.0)
CAR_SPAWN_Y_RANGE: tuple[float, float] = (-4500.0, -200.0)   # blue half only
BALL_SPAWN_X_RANGE: tuple[float, float] = (-2000.0, 2000.0)
BALL_SPAWN_Y_RANGE: tuple[float, float] = (-2000.0, 4500.0)

# ---------------------------------------------------------------------------
# Kickoff spawn positions [(x, y, z, yaw), ...] for blue team
# ---------------------------------------------------------------------------
# Yaw angles computed so the car faces the ball at centre (0, 0).
# Convention: yaw=0 → facing +x, yaw=π/2 → facing +y (orange goal side).
KICKOFF_POSITIONS: list[tuple[float, float, float, float]] = [
    ( 2048.0, -2560.0, 17.0, math.atan2( 2560.0, -2048.0)),  # right corner
    (-2048.0, -2560.0, 17.0, math.atan2( 2560.0,  2048.0)),  # left corner
    (  256.0, -3840.0, 17.0, math.atan2( 3840.0,  -256.0)),  # right back
    ( -256.0, -3840.0, 17.0, math.atan2( 3840.0,   256.0)),  # left back
    (    0.0, -4608.0, 17.0, math.pi / 2),                   # back centre
]
KICKOFF_BOOST: float = 33.0   # boost % at the start of a Rocket League kickoff

# ---------------------------------------------------------------------------
# Coevolution
# ---------------------------------------------------------------------------
COEVO_N_OPPONENTS: int = 3   # Number of opponents each individual faces per generation

# ---------------------------------------------------------------------------
# NEAT-style topology evolution
# ---------------------------------------------------------------------------
NEAT_INITIAL_HIDDEN: int = 16           # Starting hidden-layer size for topology evolution
NEAT_MIN_HIDDEN: int = 4                # Minimum neurons in any hidden layer
NEAT_MAX_HIDDEN: int = 128              # Maximum neurons in any hidden layer
NEAT_TOPOLOGY_ADD_PROB: float = 0.05    # Probability of adding a neuron per topology mutation call
NEAT_TOPOLOGY_REMOVE_PROB: float = 0.03 # Probability of removing a neuron per topology mutation call

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
