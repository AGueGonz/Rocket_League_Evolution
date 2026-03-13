"""RLGym v2 environment wrapper for the goal-scoring scenario.

Provides:
  - FixedScenarioMutator      – spawns car facing orange goal, ball at centre
  - RandomizedScenarioMutator – spawns car and ball at random positions each episode
  - KickoffScenarioMutator    – spawns car at a random standard kickoff position, ball at centre
  - GoalScoringObs            – 20-dim normalised observation, tracks ball touches
  - ContinuousActionParser    – maps tanh 8-vector to (TICK_SKIP, 8) engine action
  - StepLimitCondition        – truncates after MAX_STEPS decision steps
  - GoalScoringEnv            – high-level wrapper; call run_episode(network)
  - make_env()                – factory that returns a GoalScoringEnv
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from rlgym.api import RLGym
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.done_conditions import GoalCondition
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence

import math

from src.config import (
    BALL_SPAWN_X_RANGE,
    BALL_SPAWN_Y_RANGE,
    CAR_SPAWN_X_RANGE,
    CAR_SPAWN_Y_RANGE,
    KICKOFF_BOOST,
    KICKOFF_POSITIONS,
    MAX_STEPS,
    TICK_SKIP,
)
from src.network import NeuralNetwork

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_ORANGE_GOAL_Y: float = 5120.0   # y-coordinate of the orange goal

# Normalisation scales (chosen so values land near [-1, 1])
_POS_SCALE: float = 4096.0       # field half-width  ~4096
_VEL_SCALE: float = 2300.0       # max car speed     ~2300 uu/s
_ANG_VEL_SCALE: float = 5.5      # max angular vel   ~5.5 rad/s
_BALL_VEL_SCALE: float = 6000.0  # max ball speed    ~6000 uu/s


# ---------------------------------------------------------------------------
# State Mutator: fixed spawn positions
# ---------------------------------------------------------------------------

class FixedScenarioMutator:
    """Place the blue-team car at mid-field facing the orange goal.

    Car spawn: (0, -2048, 17), yaw = π/2 (facing +y / orange goal).
    Ball spawn: (0, 0, 93) – centre field, resting height.
    Full boost given at start of each episode.
    """

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        """Modify state in-place before the engine initialises the episode."""
        for car in state.cars.values():
            car.physics.position = np.array([0.0, -2048.0, 17.0], dtype=np.float32)
            car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            # euler_angles = [pitch, yaw, roll]; yaw=π/2 → facing +y (orange goal)
            car.physics.euler_angles = np.array([0.0, np.pi / 2, 0.0], dtype=np.float32)
            car.boost_amount = 100.0

        state.ball.position = np.array([0.0, 0.0, 93.0], dtype=np.float32)
        state.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)


# ---------------------------------------------------------------------------
# State Mutator: randomised spawn positions
# ---------------------------------------------------------------------------

class RandomizedScenarioMutator:
    """Spawn the car and ball at random positions each episode.

    Car spawn: uniformly sampled x ∈ CAR_SPAWN_X_RANGE, y ∈ CAR_SPAWN_Y_RANGE
               (blue half of the field), z = 17, random yaw ∈ [-π, π].
    Ball spawn: uniformly sampled x ∈ BALL_SPAWN_X_RANGE, y ∈ BALL_SPAWN_Y_RANGE,
                z = 93 (resting height), zero velocity.
    Full boost given at episode start.

    Args:
        rng: Optional numpy random Generator.  If None, a new Generator is
             created from system entropy (fully random across episodes).
    """

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self._rng: np.random.Generator = (
            rng if rng is not None else np.random.default_rng()
        )

    def apply(self, state: GameState, shared_info: dict) -> None:
        """Modify state in-place with randomised car and ball positions."""
        rng = self._rng
        for car in state.cars.values():
            car.physics.position = np.array(
                [rng.uniform(*CAR_SPAWN_X_RANGE), rng.uniform(*CAR_SPAWN_Y_RANGE), 17.0],
                dtype=np.float32,
            )
            car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            car.physics.euler_angles = np.array(
                [0.0, rng.uniform(-np.pi, np.pi), 0.0], dtype=np.float32
            )
            car.boost_amount = 100.0

        state.ball.position = np.array(
            [rng.uniform(*BALL_SPAWN_X_RANGE), rng.uniform(*BALL_SPAWN_Y_RANGE), 93.0],
            dtype=np.float32,
        )
        state.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)


# ---------------------------------------------------------------------------
# State Mutator: standard Rocket League kickoff positions
# ---------------------------------------------------------------------------

class KickoffScenarioMutator:
    """Place the blue-team car at a randomly-selected standard kickoff position.

    Randomly picks one of the 5 standard Rocket League kickoff spawn positions
    each episode and orients the car to face the ball at centre field.  The ball
    is placed at centre (0, 0, 93) with zero velocity.  Boost is set to
    KICKOFF_BOOST (33) to match actual Rocket League kickoff conditions.

    Kickoff positions (blue side):
      - Right corner : ( 2048, -2560) facing upper-left
      - Left corner  : (-2048, -2560) facing upper-right
      - Right back   : (  256, -3840) facing up-left
      - Left back    : ( -256, -3840) facing up-right
      - Back centre  : (    0, -4608) facing straight up (+y)

    Args:
        rng: Optional numpy random Generator.  If None, a new Generator is
             created from system entropy (fully random across episodes).
    """

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self._rng: np.random.Generator = (
            rng if rng is not None else np.random.default_rng()
        )

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        """Select one kickoff position at random and place the car and ball."""
        idx = int(self._rng.integers(0, len(KICKOFF_POSITIONS)))
        x, y, z, yaw = KICKOFF_POSITIONS[idx]

        for car in state.cars.values():
            car.physics.position = np.array([x, y, z], dtype=np.float32)
            car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            car.physics.euler_angles = np.array([0.0, yaw, 0.0], dtype=np.float32)
            car.boost_amount = KICKOFF_BOOST

        state.ball.position = np.array([0.0, 0.0, 93.0], dtype=np.float32)
        state.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)


# ---------------------------------------------------------------------------
# Observation Builder: 20-dimensional
# ---------------------------------------------------------------------------

class GoalScoringObs:
    """Build 20-dimensional normalised observations and track ball touches.

    Observation layout (indices → content, normalisation):
      [0:3]   car position        / _POS_SCALE
      [3:6]   car linear velocity / _VEL_SCALE
      [6:9]   car angular vel     / _ANG_VEL_SCALE
      [9:12]  car euler angles    / π   (pitch, yaw, roll)
      [12:15] ball position       / _POS_SCALE
      [15:18] ball linear vel     / _BALL_VEL_SCALE
      [18:20] (ball_pos - car_pos) x,y / _POS_SCALE  (relative ball direction)
    """

    def __init__(self) -> None:
        self.episode_ball_touches: int = 0

    def get_obs_space(self, agent: int) -> tuple:
        return ("real", 20)

    def reset(
        self,
        agents: List[int],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        self.episode_ball_touches = 0

    def build_obs(
        self,
        agents: List[int],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[int, np.ndarray]:
        # Accumulate ball touches this tick across all agents
        self.episode_ball_touches += sum(
            car.ball_touches for car in state.cars.values()
        )

        obs: Dict[int, np.ndarray] = {}
        for agent in agents:
            cp = state.cars[agent].physics
            bp = state.ball
            rel_xy = (bp.position[:2] - cp.position[:2]) / _POS_SCALE

            obs[agent] = np.concatenate([
                cp.position / _POS_SCALE,          # [0:3]
                cp.linear_velocity / _VEL_SCALE,   # [3:6]
                cp.angular_velocity / _ANG_VEL_SCALE,  # [6:9]
                cp.euler_angles / np.pi,            # [9:12]
                bp.position / _POS_SCALE,           # [12:15]
                bp.linear_velocity / _BALL_VEL_SCALE,  # [15:18]
                rel_xy,                             # [18:20]
            ]).astype(np.float64)
        return obs


# ---------------------------------------------------------------------------
# Action Parser: continuous 8-vector → (TICK_SKIP, 8) engine action
# ---------------------------------------------------------------------------

class ContinuousActionParser:
    """Map a tanh 8-vector from the network to an engine action array.

    Continuous outputs (indices 0-4): throttle, steer, pitch, yaw, roll.
    Binary outputs (indices 5-7): jump, boost, handbrake – thresholded at 0.
    The action is repeated TICK_SKIP times to match the simulation tick skip.
    """

    def get_action_space(self, agent: int) -> tuple:
        return ("continuous", 8)

    def reset(
        self,
        agents: List[int],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        pass

    def parse_actions(
        self,
        actions: Dict[int, np.ndarray],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[int, np.ndarray]:
        result: Dict[int, np.ndarray] = {}
        for agent, action in actions.items():
            a = np.array(action, dtype=np.float64)
            # Threshold binary controls
            a[5] = 1.0 if a[5] > 0.0 else 0.0  # jump
            a[6] = 1.0 if a[6] > 0.0 else 0.0  # boost
            a[7] = 1.0 if a[7] > 0.0 else 0.0  # handbrake
            # Tile to (TICK_SKIP, 8) so the engine simulates TICK_SKIP ticks
            result[agent] = np.tile(a, (TICK_SKIP, 1))
        return result


# ---------------------------------------------------------------------------
# Step-based truncation condition
# ---------------------------------------------------------------------------

class StepLimitCondition:
    """Truncate the episode after MAX_STEPS decision steps."""

    def __init__(self) -> None:
        self._steps: Dict[int, int] = {}

    def reset(
        self,
        agents: List[int],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        self._steps = {agent: 0 for agent in agents}

    def is_done(
        self,
        agents: List[int],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[int, bool]:
        result: Dict[int, bool] = {}
        for agent in agents:
            self._steps[agent] = self._steps.get(agent, 0) + 1
            result[agent] = self._steps[agent] >= MAX_STEPS
        return result


# ---------------------------------------------------------------------------
# Dummy reward function (fitness is computed externally by fitness.py)
# ---------------------------------------------------------------------------

class _NoReward:
    def reset(
        self,
        agents: List[int],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        pass

    def get_rewards(
        self,
        agents: List[int],
        state: GameState,
        is_terminated: Dict[int, bool],
        is_truncated: Dict[int, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[int, float]:
        return {agent: 0.0 for agent in agents}


# ---------------------------------------------------------------------------
# High-level wrapper
# ---------------------------------------------------------------------------

class GoalScoringEnv:
    """High-level wrapper around the RLGym goal-scoring environment.

    Usage::

        env = GoalScoringEnv()                          # randomised spawns (default)
        env = GoalScoringEnv(randomize=False)           # fixed spawn positions (legacy)
        env = GoalScoringEnv(scenario="kickoff")        # standard kickoff positions
        env = GoalScoringEnv(scenario="random")         # randomised spawns
        env = GoalScoringEnv(scenario="fixed")          # fixed mid-field spawn
        result = env.run_episode(network)
        # result is a dict – see run_episode docstring

    Args:
        randomize: Legacy boolean flag.  Ignored when ``scenario`` is provided.
                   If True (default) and no scenario given, uses "random" spawns.
                   If False, uses the "fixed" mid-field scenario.
        scenario:  Spawn strategy to use.  One of:
                   - ``"random"``  – RandomizedScenarioMutator (default when
                                     randomize=True and scenario is None)
                   - ``"fixed"``   – FixedScenarioMutator
                   - ``"kickoff"`` – KickoffScenarioMutator (5 standard positions)
                   When provided, takes precedence over ``randomize``.
    """

    def __init__(self, randomize: bool = True, scenario: str | None = None) -> None:
        # scenario takes precedence; fall back to the legacy randomize flag
        if scenario is None:
            scenario = "random" if randomize else "fixed"

        self._obs_builder = GoalScoringObs()
        if scenario == "kickoff":
            scenario_mutator = KickoffScenarioMutator()
        elif scenario == "fixed":
            scenario_mutator = FixedScenarioMutator()
        else:  # "random" (default)
            scenario_mutator = RandomizedScenarioMutator()
        self._env: RLGym = RLGym(
            state_mutator=MutatorSequence(
                FixedTeamSizeMutator(blue_size=1, orange_size=0),
                scenario_mutator,
            ),
            obs_builder=self._obs_builder,
            action_parser=ContinuousActionParser(),
            reward_fn=_NoReward(),
            transition_engine=RocketSimEngine(rlbot_delay=False),
            termination_cond=GoalCondition(),
            truncation_cond=StepLimitCondition(),
        )

    def run_episode(self, network: NeuralNetwork) -> dict:
        """Evaluate one episode and return aggregate statistics for fitness.py.

        Args:
            network: NeuralNetwork whose forward pass supplies actions.

        Returns:
            dict with keys:
              goal_scored (bool)       – True if the agent scored a goal.
              steps (int)              – Decision steps taken this episode.
              ball_touches (int)       – Total ball touches during episode.
              proximity_sum (float)    – Sum of 1/(dist_to_ball + 1) per step.
              ball_vel_goal_sum (float)– Sum of positive ball-y-velocity per step
                                         (unscaled, uu/s).
        """
        obs_dict = self._env.reset()
        agent_id: str = next(iter(obs_dict))

        goal_scored = False
        steps = 0
        proximity_sum = 0.0
        ball_vel_goal_sum = 0.0

        while True:
            obs = obs_dict[agent_id]

            # Unscale position/velocity from obs for metric accumulation
            car_pos = obs[0:3] * _POS_SCALE
            ball_pos = obs[12:15] * _POS_SCALE
            ball_vel_y = obs[16] * _BALL_VEL_SCALE  # y-component toward orange goal

            distance = float(np.linalg.norm(ball_pos - car_pos))
            proximity_sum += 1.0 / (distance + 1.0)
            ball_vel_goal_sum += float(max(0.0, ball_vel_y))

            action = network.forward(obs)
            obs_dict, _, terminated, truncated = self._env.step({agent_id: action})
            steps += 1

            if terminated[agent_id] or truncated[agent_id]:
                goal_scored = bool(terminated[agent_id])
                break

        return {
            "goal_scored": goal_scored,
            "steps": steps,
            "ball_touches": self._obs_builder.episode_ball_touches,
            "proximity_sum": proximity_sum,
            "ball_vel_goal_sum": ball_vel_goal_sum,
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_env(randomize: bool = True, scenario: str | None = None) -> GoalScoringEnv:
    """Create and return a GoalScoringEnv for the goal-scoring scenario.

    Args:
        randomize: Legacy flag – ignored when ``scenario`` is provided.
                   If True (default), uses "random" spawns; if False, "fixed".
        scenario:  Spawn strategy: ``"random"``, ``"fixed"``, or ``"kickoff"``.
                   When provided, takes precedence over ``randomize``.

    Returns:
        GoalScoringEnv instance ready for episode evaluation.
    """
    return GoalScoringEnv(randomize=randomize, scenario=scenario)


# ---------------------------------------------------------------------------
# 1v1 environment classes
# ---------------------------------------------------------------------------


class TwoPlayerScenarioMutator:
    """Place blue and orange cars at symmetric standard kickoff positions.

    Picks one of the 5 standard Rocket League kickoff positions for the blue
    car; the orange car is placed at the field-symmetric mirror position
    (negate both x and y, yaw += π).  Ball spawns at centre (0, 0, 93) with
    zero velocity.  Both cars receive KICKOFF_BOOST.

    Args:
        rng: Optional numpy random Generator.  A new seeded Generator is
             created if None.
    """

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self._rng: np.random.Generator = (
            rng if rng is not None else np.random.default_rng()
        )

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        """Place both cars at symmetric kickoff positions and reset the ball."""
        idx = int(self._rng.integers(0, len(KICKOFF_POSITIONS)))
        bx, by, bz, b_yaw = KICKOFF_POSITIONS[idx]

        # Orange mirrors blue: rotate field 180° around z (negate x and y)
        ox, oy, oz = -bx, -by, bz
        o_yaw = b_yaw + math.pi
        if o_yaw > math.pi:
            o_yaw -= 2.0 * math.pi

        for agent_id, car in state.cars.items():
            car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            car.boost_amount = KICKOFF_BOOST
            if "blue" in str(agent_id):
                car.physics.position = np.array([bx, by, bz], dtype=np.float32)
                car.physics.euler_angles = np.array([0.0, b_yaw, 0.0], dtype=np.float32)
            else:  # orange
                car.physics.position = np.array([ox, oy, oz], dtype=np.float32)
                car.physics.euler_angles = np.array([0.0, o_yaw, 0.0], dtype=np.float32)

        state.ball.position = np.array([0.0, 0.0, 93.0], dtype=np.float32)
        state.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)


class TwoPlayerObs:
    """Build 20-dimensional observations for both blue and orange cars.

    Blue receives a normal obs (same layout as GoalScoringObs).  Orange
    receives a y-axis-mirrored obs so the same network can be used for both
    sides: in orange's view the attacking direction is +y (toward what is
    actually the blue goal), matching the blue car's frame of reference.

    The y-mirror transformation applied to orange's observation:
      - position   : (x, -y, z)
      - linear_vel : (vx, -vy, vz)
      - angular_vel: (-ax, ay, -az)  [pseudovector under y-reflection]
      - euler_angles: (pitch, -yaw, roll)
      - ball_pos   : (bx, -by, bz)
      - ball_vel   : (bvx, -bvy, bvz)
      - rel_xy     : computed from mirrored positions

    Ball-touch counts are tracked per team.
    """

    def __init__(self) -> None:
        self.blue_ball_touches: int = 0
        self.orange_ball_touches: int = 0

    def get_obs_space(self, agent: int) -> tuple:
        return ("real", 20)

    def reset(
        self,
        agents: List[int],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        self.blue_ball_touches = 0
        self.orange_ball_touches = 0

    def build_obs(
        self,
        agents: List[int],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[int, np.ndarray]:
        # Accumulate ball touches per team
        for agent_id, car in state.cars.items():
            if "blue" in str(agent_id):
                self.blue_ball_touches += car.ball_touches
            else:
                self.orange_ball_touches += car.ball_touches

        bp = state.ball
        obs: Dict[int, np.ndarray] = {}

        for agent in agents:
            cp = state.cars[agent].physics
            is_orange = "orange" in str(agent)

            if not is_orange:
                # Blue: standard observation
                rel_xy = (bp.position[:2] - cp.position[:2]) / _POS_SCALE
                obs[agent] = np.concatenate([
                    cp.position / _POS_SCALE,
                    cp.linear_velocity / _VEL_SCALE,
                    cp.angular_velocity / _ANG_VEL_SCALE,
                    cp.euler_angles / np.pi,
                    bp.position / _POS_SCALE,
                    bp.linear_velocity / _BALL_VEL_SCALE,
                    rel_xy,
                ]).astype(np.float64)
            else:
                # Orange: y-mirrored observation
                car_pos = np.array([cp.position[0], -cp.position[1], cp.position[2]])
                car_vel = np.array([cp.linear_velocity[0], -cp.linear_velocity[1], cp.linear_velocity[2]])
                # Pseudovector under y-reflection: ax,az flip sign
                car_ang_vel = np.array([-cp.angular_velocity[0], cp.angular_velocity[1], -cp.angular_velocity[2]])
                car_euler = np.array([cp.euler_angles[0], -cp.euler_angles[1], cp.euler_angles[2]])
                ball_pos = np.array([bp.position[0], -bp.position[1], bp.position[2]])
                ball_vel = np.array([bp.linear_velocity[0], -bp.linear_velocity[1], bp.linear_velocity[2]])
                rel_xy = (ball_pos[:2] - car_pos[:2]) / _POS_SCALE

                obs[agent] = np.concatenate([
                    car_pos / _POS_SCALE,
                    car_vel / _VEL_SCALE,
                    car_ang_vel / _ANG_VEL_SCALE,
                    car_euler / np.pi,
                    ball_pos / _POS_SCALE,
                    ball_vel / _BALL_VEL_SCALE,
                    rel_xy,
                ]).astype(np.float64)

        return obs


class OneVsOneEnv:
    """1v1 environment wrapper for coevolution.

    Both cars use the same 20-dimensional observation space.  Orange's
    observation is y-axis mirrored by TwoPlayerObs so the same network
    weights produce symmetric behaviour for both sides.

    Usage::

        env = OneVsOneEnv()
        blue_stats, orange_stats = env.run_episode(blue_network, orange_network)
    """

    def __init__(self) -> None:
        self._obs_builder = TwoPlayerObs()
        self._env: RLGym = RLGym(
            state_mutator=MutatorSequence(
                FixedTeamSizeMutator(blue_size=1, orange_size=1),
                TwoPlayerScenarioMutator(),
            ),
            obs_builder=self._obs_builder,
            action_parser=ContinuousActionParser(),
            reward_fn=_NoReward(),
            transition_engine=RocketSimEngine(rlbot_delay=False),
            termination_cond=GoalCondition(),
            truncation_cond=StepLimitCondition(),
        )

    def run_episode(
        self,
        blue_network: NeuralNetwork,
        orange_network: NeuralNetwork,
    ) -> tuple[dict, dict]:
        """Run one 1v1 episode and return per-team stats for fitness.py.

        The blue car attacks the orange goal (+y direction).  The orange car
        attacks the blue goal (-y direction in world space, but the observation
        it receives is y-mirrored so its network sees the same convention).

        Who scored is inferred from the ball's y-position at the moment of
        termination: if the ball ended on the orange side (y > 0) blue scored,
        if on the blue side (y < 0) orange scored.

        Args:
            blue_network: NeuralNetwork controlling the blue car.
            orange_network: NeuralNetwork controlling the orange car.

        Returns:
            Tuple (blue_stats, orange_stats), each a dict with keys:
              goal_scored (bool)       – True if this team scored.
              steps (int)              – Decision steps taken.
              ball_touches (int)       – Total ball touches by this team.
              proximity_sum (float)    – Sum of 1/(dist_to_ball + 1) per step.
              ball_vel_goal_sum (float)– Sum of positive ball-vel-toward-own-goal
                                         per step (from each team's obs frame).
        """
        obs_dict = self._env.reset()
        blue_id = "blue-0"
        orange_id = "orange-0"

        steps = 0
        blue_proximity_sum = 0.0
        blue_ball_vel_goal_sum = 0.0
        orange_proximity_sum = 0.0
        orange_ball_vel_goal_sum = 0.0
        last_ball_pos_y = 0.0  # raw world y-coordinate of ball (for scoring detection)

        while True:
            blue_obs = obs_dict[blue_id]
            orange_obs = obs_dict[orange_id]

            # Accumulate metrics (both obs use the same scale convention)
            blue_car_pos = blue_obs[0:3] * _POS_SCALE
            blue_ball_pos = blue_obs[12:15] * _POS_SCALE
            blue_ball_vel_y = blue_obs[16] * _BALL_VEL_SCALE

            blue_dist = float(np.linalg.norm(blue_ball_pos - blue_car_pos))
            blue_proximity_sum += 1.0 / (blue_dist + 1.0)
            blue_ball_vel_goal_sum += float(max(0.0, blue_ball_vel_y))

            # orange_obs is y-mirrored: index 16 is orange's "toward-goal" vel
            orange_car_pos = orange_obs[0:3] * _POS_SCALE
            orange_ball_pos = orange_obs[12:15] * _POS_SCALE
            orange_ball_vel_y = orange_obs[16] * _BALL_VEL_SCALE

            orange_dist = float(np.linalg.norm(orange_ball_pos - orange_car_pos))
            orange_proximity_sum += 1.0 / (orange_dist + 1.0)
            orange_ball_vel_goal_sum += float(max(0.0, orange_ball_vel_y))

            # Track raw ball y for goal attribution (blue_obs pos is not mirrored)
            last_ball_pos_y = float(blue_obs[13] * _POS_SCALE)

            blue_action = blue_network.forward(blue_obs)
            orange_action = orange_network.forward(orange_obs)

            obs_dict, _, terminated, truncated = self._env.step(
                {blue_id: blue_action, orange_id: orange_action}
            )
            steps += 1

            if terminated[blue_id] or truncated[blue_id]:
                break

        # Determine who scored (if anyone did)
        any_goal = bool(terminated[blue_id])
        blue_scored = any_goal and last_ball_pos_y > 0.0
        orange_scored = any_goal and last_ball_pos_y <= 0.0

        blue_stats = {
            "goal_scored": blue_scored,
            "steps": steps,
            "ball_touches": self._obs_builder.blue_ball_touches,
            "proximity_sum": blue_proximity_sum,
            "ball_vel_goal_sum": blue_ball_vel_goal_sum,
        }
        orange_stats = {
            "goal_scored": orange_scored,
            "steps": steps,
            "ball_touches": self._obs_builder.orange_ball_touches,
            "proximity_sum": orange_proximity_sum,
            "ball_vel_goal_sum": orange_ball_vel_goal_sum,
        }
        return blue_stats, orange_stats
