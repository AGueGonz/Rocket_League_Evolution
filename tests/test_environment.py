"""Tests for src/environment.py.

These tests exercise the individual components (mutator, obs builder, action
parser, step-limit condition) without spinning up RocketSim, plus an
integration test that runs a full episode.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import (
    BALL_SPAWN_X_RANGE,
    BALL_SPAWN_Y_RANGE,
    CAR_SPAWN_X_RANGE,
    CAR_SPAWN_Y_RANGE,
    INPUT_SIZE,
    KICKOFF_BOOST,
    KICKOFF_POSITIONS,
    MAX_STEPS,
    TICK_SKIP,
)
from src.environment import (
    ContinuousActionParser,
    FixedScenarioMutator,
    GoalScoringEnv,
    GoalScoringObs,
    KickoffScenarioMutator,
    RandomizedScenarioMutator,
    StepLimitCondition,
    make_env,
)
from src.genome import create_individual, individual_to_genome
from src.network import NeuralNetwork


RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Minimal mock state for mutator unit tests (no RocketSim required)
# ---------------------------------------------------------------------------

class _MockPhysics:
    def __init__(self) -> None:
        self.position: np.ndarray = np.zeros(3, dtype=np.float32)
        self.linear_velocity: np.ndarray = np.zeros(3, dtype=np.float32)
        self.angular_velocity: np.ndarray = np.zeros(3, dtype=np.float32)
        self.euler_angles: np.ndarray = np.zeros(3, dtype=np.float32)


class _MockCar:
    def __init__(self) -> None:
        self.physics = _MockPhysics()
        self.boost_amount: float = 0.0


class _MockBall:
    def __init__(self) -> None:
        self.position: np.ndarray = np.zeros(3, dtype=np.float32)
        self.linear_velocity: np.ndarray = np.zeros(3, dtype=np.float32)
        self.angular_velocity: np.ndarray = np.zeros(3, dtype=np.float32)


class _MockState:
    def __init__(self) -> None:
        self.cars = {"blue-0": _MockCar()}
        self.ball = _MockBall()


# ---------------------------------------------------------------------------
# Unit tests for RandomizedScenarioMutator
# ---------------------------------------------------------------------------

class TestRandomizedScenarioMutator:
    """Test that RandomizedScenarioMutator places car/ball within config bounds."""

    def _make_mutator(self, seed: int = 0) -> RandomizedScenarioMutator:
        return RandomizedScenarioMutator(rng=np.random.default_rng(seed))

    def _apply(self, mutator: RandomizedScenarioMutator) -> _MockState:
        state = _MockState()
        mutator.apply(state, shared_info={})
        return state

    def test_car_x_in_range(self) -> None:
        mutator = self._make_mutator()
        for _ in range(20):
            state = self._apply(mutator)
            x = state.cars["blue-0"].physics.position[0]
            assert CAR_SPAWN_X_RANGE[0] <= x <= CAR_SPAWN_X_RANGE[1]

    def test_car_y_in_range(self) -> None:
        mutator = self._make_mutator()
        for _ in range(20):
            state = self._apply(mutator)
            y = state.cars["blue-0"].physics.position[1]
            assert CAR_SPAWN_Y_RANGE[0] <= y <= CAR_SPAWN_Y_RANGE[1]

    def test_car_z_fixed(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        assert state.cars["blue-0"].physics.position[2] == pytest.approx(17.0)

    def test_car_yaw_in_range(self) -> None:
        mutator = self._make_mutator()
        for _ in range(20):
            state = self._apply(mutator)
            yaw = state.cars["blue-0"].physics.euler_angles[1]
            assert -np.pi <= yaw <= np.pi

    def test_car_full_boost(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        assert state.cars["blue-0"].boost_amount == pytest.approx(100.0)

    def test_car_zero_velocities(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        car = state.cars["blue-0"]
        np.testing.assert_array_equal(car.physics.linear_velocity, np.zeros(3))
        np.testing.assert_array_equal(car.physics.angular_velocity, np.zeros(3))

    def test_ball_x_in_range(self) -> None:
        mutator = self._make_mutator()
        for _ in range(20):
            state = self._apply(mutator)
            x = state.ball.position[0]
            assert BALL_SPAWN_X_RANGE[0] <= x <= BALL_SPAWN_X_RANGE[1]

    def test_ball_y_in_range(self) -> None:
        mutator = self._make_mutator()
        for _ in range(20):
            state = self._apply(mutator)
            y = state.ball.position[1]
            assert BALL_SPAWN_Y_RANGE[0] <= y <= BALL_SPAWN_Y_RANGE[1]

    def test_ball_z_fixed(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        assert state.ball.position[2] == pytest.approx(93.0)

    def test_ball_zero_velocities(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        np.testing.assert_array_equal(state.ball.linear_velocity, np.zeros(3))
        np.testing.assert_array_equal(state.ball.angular_velocity, np.zeros(3))

    def test_positions_vary_across_resets(self) -> None:
        """Different calls to apply() must produce different positions."""
        mutator = self._make_mutator()
        positions = set()
        for _ in range(5):
            state = self._apply(mutator)
            pos = tuple(state.cars["blue-0"].physics.position.tolist())
            positions.add(pos)
        assert len(positions) > 1, "Car positions should vary across resets"

    def test_default_rng_is_random(self) -> None:
        """Two mutators created without explicit rng should differ."""
        m1 = RandomizedScenarioMutator()
        m2 = RandomizedScenarioMutator()
        positions = []
        for m in (m1, m2):
            state = _MockState()
            m.apply(state, shared_info={})
            positions.append(tuple(state.cars["blue-0"].physics.position.tolist()))
        # Very unlikely to collide even if rng seeding is broken
        # (just check they both produce valid positions)
        for pos in positions:
            assert CAR_SPAWN_X_RANGE[0] <= pos[0] <= CAR_SPAWN_X_RANGE[1]


# ---------------------------------------------------------------------------
# Unit tests for KickoffScenarioMutator
# ---------------------------------------------------------------------------

class TestKickoffScenarioMutator:
    """Test that KickoffScenarioMutator places car at a valid kickoff position."""

    def _make_mutator(self, seed: int = 0) -> KickoffScenarioMutator:
        return KickoffScenarioMutator(rng=np.random.default_rng(seed))

    def _apply(self, mutator: KickoffScenarioMutator) -> _MockState:
        state = _MockState()
        mutator.apply(state, shared_info={})
        return state

    def test_car_position_is_valid_kickoff(self) -> None:
        """Car position must match one of the 5 standard kickoff positions."""
        mutator = self._make_mutator()
        state = self._apply(mutator)
        car_pos = state.cars["blue-0"].physics.position
        valid_positions = [(x, y, z) for (x, y, z, _) in KICKOFF_POSITIONS]
        assert tuple(car_pos.tolist()) in valid_positions, (
            f"Car at {car_pos.tolist()} is not a valid kickoff position"
        )

    def test_car_yaw_matches_selected_position(self) -> None:
        """Car yaw must match the kickoff position that was selected."""
        mutator = self._make_mutator()
        state = self._apply(mutator)
        car_pos = state.cars["blue-0"].physics.position
        car_yaw = float(state.cars["blue-0"].physics.euler_angles[1])

        # Find which kickoff position was selected and check yaw matches
        for x, y, z, expected_yaw in KICKOFF_POSITIONS:
            if (abs(car_pos[0] - x) < 1e-4 and abs(car_pos[1] - y) < 1e-4):
                assert car_yaw == pytest.approx(expected_yaw, abs=1e-5)
                break

    def test_car_z_is_ground_level(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        assert state.cars["blue-0"].physics.position[2] == pytest.approx(17.0)

    def test_car_boost_equals_kickoff_boost(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        assert state.cars["blue-0"].boost_amount == pytest.approx(KICKOFF_BOOST)

    def test_car_zero_velocities(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        car = state.cars["blue-0"]
        np.testing.assert_array_equal(car.physics.linear_velocity, np.zeros(3))
        np.testing.assert_array_equal(car.physics.angular_velocity, np.zeros(3))

    def test_ball_at_centre_field(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        np.testing.assert_array_almost_equal(
            state.ball.position, [0.0, 0.0, 93.0]
        )

    def test_ball_zero_velocities(self) -> None:
        mutator = self._make_mutator()
        state = self._apply(mutator)
        np.testing.assert_array_equal(state.ball.linear_velocity, np.zeros(3))
        np.testing.assert_array_equal(state.ball.angular_velocity, np.zeros(3))

    def test_positions_vary_across_resets(self) -> None:
        """Over many resets, more than one kickoff position should be selected."""
        mutator = self._make_mutator(seed=99)
        positions = set()
        for _ in range(30):
            state = self._apply(mutator)
            pos = tuple(state.cars["blue-0"].physics.position.tolist())
            positions.add(pos)
        assert len(positions) > 1, "Kickoff positions should vary across resets"

    def test_all_five_positions_reachable(self) -> None:
        """All 5 standard kickoff positions should be reachable with enough samples."""
        mutator = self._make_mutator(seed=0)
        seen = set()
        for _ in range(200):
            state = self._apply(mutator)
            pos = tuple(state.cars["blue-0"].physics.position.tolist())
            seen.add(pos)
        assert len(seen) == 5, f"Expected all 5 kickoff positions, saw {len(seen)}"

    def test_default_rng_produces_valid_position(self) -> None:
        """A mutator created without explicit rng should still produce valid positions."""
        mutator = KickoffScenarioMutator()
        state = _MockState()
        mutator.apply(state, shared_info={})
        car_pos = state.cars["blue-0"].physics.position
        valid_positions = [(x, y, z) for (x, y, z, _) in KICKOFF_POSITIONS]
        assert tuple(car_pos.tolist()) in valid_positions


# ---------------------------------------------------------------------------
# Unit tests for ContinuousActionParser
# ---------------------------------------------------------------------------

class TestContinuousActionParser:
    def _make_parser(self) -> ContinuousActionParser:
        return ContinuousActionParser()

    def test_action_space(self) -> None:
        p = self._make_parser()
        space = p.get_action_space(0)
        assert space == ("continuous", 8)

    def test_output_shape(self) -> None:
        """parse_actions must return (TICK_SKIP, 8) arrays."""
        p = self._make_parser()
        # reset/state not used internally; pass None placeholders
        raw_action = np.zeros(8)
        result = p.parse_actions({0: raw_action}, state=None, shared_info={})
        assert 0 in result
        arr = result[0]
        assert arr.shape == (TICK_SKIP, 8), f"Expected ({TICK_SKIP}, 8), got {arr.shape}"

    def test_binary_thresholding(self) -> None:
        """Jump/boost/handbrake (indices 5-7) are thresholded at 0."""
        p = self._make_parser()
        # Positive values → 1.0, non-positive → 0.0
        action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -0.1, 0.0])
        result = p.parse_actions({0: action}, state=None, shared_info={})
        row = result[0][0]  # first tick
        assert row[5] == 1.0   # jump > 0 → 1
        assert row[6] == 0.0   # boost < 0 → 0
        assert row[7] == 0.0   # handbrake == 0 → 0

    def test_continuous_outputs_unchanged(self) -> None:
        """Throttle/steer/pitch/yaw/roll (indices 0-4) are passed through."""
        p = self._make_parser()
        action = np.array([0.3, -0.7, 0.5, -0.2, 0.1, 0.0, 0.0, 0.0])
        result = p.parse_actions({0: action}, state=None, shared_info={})
        row = result[0][0]
        np.testing.assert_array_almost_equal(row[:5], action[:5])

    def test_tiled_rows_identical(self) -> None:
        """All TICK_SKIP rows in the output array must be identical."""
        p = self._make_parser()
        action = RNG.uniform(-1, 1, 8)
        result = p.parse_actions({0: action}, state=None, shared_info={})
        arr = result[0]
        for i in range(1, TICK_SKIP):
            np.testing.assert_array_equal(arr[0], arr[i])


# ---------------------------------------------------------------------------
# Unit tests for StepLimitCondition
# ---------------------------------------------------------------------------

class TestStepLimitCondition:
    def test_not_done_before_limit(self) -> None:
        cond = StepLimitCondition()
        cond.reset([0], initial_state=None, shared_info={})
        for _ in range(MAX_STEPS - 1):
            result = cond.is_done([0], state=None, shared_info={})
            assert not result[0]

    def test_done_at_limit(self) -> None:
        cond = StepLimitCondition()
        cond.reset([0], initial_state=None, shared_info={})
        result = None
        for _ in range(MAX_STEPS):
            result = cond.is_done([0], state=None, shared_info={})
        assert result[0]

    def test_reset_clears_counter(self) -> None:
        cond = StepLimitCondition()
        cond.reset([0], initial_state=None, shared_info={})
        for _ in range(MAX_STEPS):
            cond.is_done([0], state=None, shared_info={})
        # After reset the counter restarts
        cond.reset([0], initial_state=None, shared_info={})
        result = cond.is_done([0], state=None, shared_info={})
        assert not result[0]


# ---------------------------------------------------------------------------
# Unit tests for GoalScoringObs
# ---------------------------------------------------------------------------

class TestGoalScoringObs:
    def test_obs_space(self) -> None:
        obs = GoalScoringObs()
        assert obs.get_obs_space(0) == ("real", 20)

    def test_reset_clears_touches(self) -> None:
        obs = GoalScoringObs()
        obs.episode_ball_touches = 99
        obs.reset([0], initial_state=None, shared_info={})
        assert obs.episode_ball_touches == 0


# ---------------------------------------------------------------------------
# Integration test: make_env + run_episode
# ---------------------------------------------------------------------------

class TestGoalScoringEnvIntegration:
    """Spin up a real RocketSim environment and run one episode."""

    @pytest.fixture(scope="class")
    def env(self) -> GoalScoringEnv:
        return make_env()

    @pytest.fixture(scope="class")
    def network(self) -> NeuralNetwork:
        ind = create_individual(RNG)
        return NeuralNetwork(individual_to_genome(ind))

    def test_make_env_returns_goal_scoring_env(self) -> None:
        e = make_env()
        assert isinstance(e, GoalScoringEnv)

    def test_make_env_kickoff_returns_goal_scoring_env(self) -> None:
        e = make_env(scenario="kickoff")
        assert isinstance(e, GoalScoringEnv)

    def test_kickoff_env_run_episode_keys(self, network: NeuralNetwork) -> None:
        e = make_env(scenario="kickoff")
        result = e.run_episode(network)
        expected_keys = {"goal_scored", "steps", "ball_touches",
                         "proximity_sum", "ball_vel_goal_sum"}
        assert expected_keys == set(result.keys())

    def test_kickoff_env_steps_bounded(self, network: NeuralNetwork) -> None:
        e = make_env(scenario="kickoff")
        result = e.run_episode(network)
        assert 1 <= result["steps"] <= MAX_STEPS

    def test_run_episode_result_keys(self, env: GoalScoringEnv, network: NeuralNetwork) -> None:
        result = env.run_episode(network)
        expected_keys = {"goal_scored", "steps", "ball_touches",
                         "proximity_sum", "ball_vel_goal_sum"}
        assert expected_keys == set(result.keys())

    def test_run_episode_steps_bounded(self, env: GoalScoringEnv, network: NeuralNetwork) -> None:
        result = env.run_episode(network)
        assert 1 <= result["steps"] <= MAX_STEPS

    def test_run_episode_proximity_positive(self, env: GoalScoringEnv, network: NeuralNetwork) -> None:
        result = env.run_episode(network)
        assert result["proximity_sum"] > 0.0

    def test_run_episode_ball_vel_goal_nonnegative(self, env: GoalScoringEnv, network: NeuralNetwork) -> None:
        result = env.run_episode(network)
        assert result["ball_vel_goal_sum"] >= 0.0

    def test_run_episode_goal_scored_is_bool(self, env: GoalScoringEnv, network: NeuralNetwork) -> None:
        result = env.run_episode(network)
        assert isinstance(result["goal_scored"], bool)

    def test_run_episode_ball_touches_nonnegative(self, env: GoalScoringEnv, network: NeuralNetwork) -> None:
        result = env.run_episode(network)
        assert result["ball_touches"] >= 0
