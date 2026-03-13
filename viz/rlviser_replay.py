"""3D replay of a saved genome using RLViser.

Launches the RLViser viewer and plays back one episode of the given genome
in real time.  Requires the rlviser-py package (``pip install rlgym[rl-rlviser]``).

Usage::

    python -m viz.rlviser_replay --genome experiments/runs/best_genome_<ts>.npy
    python -m viz.rlviser_replay --genome experiments/runs/best_genome_<ts>.npy --speed 0.5

Or from Python::

    from viz.rlviser_replay import replay_genome
    replay_genome("experiments/runs/best_genome_<ts>.npy")
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import rlviser_py as rlviser

from rlgym.api import RLGym
from rlgym.rocket_league.done_conditions import GoalCondition
from rlgym.rocket_league.rlviser import RLViserRenderer
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence

from src.config import TICK_SKIP
from src.environment import (
    ContinuousActionParser,
    FixedScenarioMutator,
    GoalScoringObs,
    StepLimitCondition,
    _NoReward,
)
from src.genome import load_genome
from src.network import genome_to_network

# Seconds per decision step at real-time speed.
# TICK_SKIP ticks at 120 Hz physics → TICK_SKIP / 120 seconds per step.
_STEP_SECONDS: float = TICK_SKIP / 120.0


def replay_genome(
    genome_path: str | Path,
    speed: float = 1.0,
) -> None:
    """Load a saved genome, run one episode, and render it live in RLViser.

    Args:
        genome_path: Path to a .npy genome file saved by run_evolution.py.
        speed: Playback speed multiplier (1.0 = real time, 0.5 = half speed,
               2.0 = double speed).  Lower values make the replay slower.
    """
    genome_path = Path(genome_path)
    genome = load_genome(genome_path)
    network = genome_to_network(genome)
    print(f"Loaded genome: {genome_path.name}  ({len(genome)} weights)")
    print(f"Starting RLViser (speed={speed}x) …")

    renderer = RLViserRenderer(tick_rate=120 / TICK_SKIP)

    env = RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=0),
            FixedScenarioMutator(),
        ),
        obs_builder=GoalScoringObs(),
        action_parser=ContinuousActionParser(),
        reward_fn=_NoReward(),
        transition_engine=RocketSimEngine(rlbot_delay=False),
        termination_cond=GoalCondition(),
        truncation_cond=StepLimitCondition(),
        renderer=renderer,
    )

    obs_dict = env.reset()
    agent_id: str = next(iter(obs_dict))

    step_delay = _STEP_SECONDS / max(speed, 1e-6)

    steps = 0
    goal_scored = False

    print("Replaying episode …  (close the RLViser window or press Ctrl-C to stop)")
    try:
        while True:
            obs = obs_dict[agent_id]
            action = network.forward(obs)
            obs_dict, _, terminated, truncated = env.step({agent_id: action})
            env.render()
            steps += 1

            time.sleep(step_delay)

            if terminated[agent_id] or truncated[agent_id]:
                goal_scored = bool(terminated[agent_id])
                break
    except KeyboardInterrupt:
        print("\nReplay interrupted by user.")
    finally:
        env.close()

    result = "GOAL SCORED" if goal_scored else "no goal"
    print(f"Episode finished — {steps} steps — {result}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D RLViser replay of a saved genome."
    )
    parser.add_argument("--genome", required=True, help="Path to .npy genome file")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (default: 1.0 = real time)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    replay_genome(args.genome, speed=args.speed)
