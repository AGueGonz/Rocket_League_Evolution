"""2D top-down trajectory visualisation for a single episode.

Usage::

    python -m viz.trajectory --genome experiments/runs/best_genome_<ts>.npy
    python -m viz.trajectory --genome experiments/runs/best_genome_<ts>.npy --save out.png

Or from Python::

    from viz.trajectory import visualize_best_genome
    visualize_best_genome("experiments/runs/best_genome_<ts>.npy", save_path="out.png")
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.environment import GoalScoringEnv, _POS_SCALE
from src.genome import load_genome
from src.network import NeuralNetwork, genome_to_network

# Rocket League field half-dimensions (unreal units)
_FIELD_HALF_X: float = 4096.0
_FIELD_HALF_Y: float = 5120.0
_GOAL_HALF_WIDTH: float = 893.0   # half-width of goal opening (~1786 uu total)
_GOAL_DEPTH: float = 880.0        # goal box depth (uu)


def record_episode(network: NeuralNetwork) -> dict:
    """Run one episode with the given network, recording car and ball positions.

    Args:
        network: NeuralNetwork to evaluate.

    Returns:
        dict with keys:
            car_positions  (np.ndarray, shape (N, 2)): x,y positions per step (uu)
            ball_positions (np.ndarray, shape (N, 2)): x,y positions per step (uu)
            goal_scored    (bool): True if a goal was scored
            steps          (int):  number of decision steps taken
    """
    env = GoalScoringEnv()
    obs_dict = env._env.reset()
    agent_id: str = next(iter(obs_dict))

    car_positions: list[np.ndarray] = []
    ball_positions: list[np.ndarray] = []
    goal_scored = False

    while True:
        obs = obs_dict[agent_id]
        # obs[0:2] = car x,y / _POS_SCALE;  obs[12:14] = ball x,y / _POS_SCALE
        car_positions.append((obs[0:2] * _POS_SCALE).copy())
        ball_positions.append((obs[12:14] * _POS_SCALE).copy())

        action = network.forward(obs)
        obs_dict, _, terminated, truncated = env._env.step({agent_id: action})

        if terminated[agent_id] or truncated[agent_id]:
            goal_scored = bool(terminated[agent_id])
            break

    return {
        "car_positions": np.array(car_positions),
        "ball_positions": np.array(ball_positions),
        "goal_scored": goal_scored,
        "steps": len(car_positions),
    }


def plot_trajectory(
    trajectory: dict,
    title: str = "Episode Trajectory",
    save_path: str | Path | None = None,
) -> None:
    """Plot a 2D top-down view of car and ball trajectories on the RL field.

    Orange goal is at the top (y = +5120); blue side is at the bottom (y = -5120).
    Circle markers = start positions; X markers = end positions.

    Args:
        trajectory: dict returned by record_episode().
        title: Plot title string.
        save_path: If provided, save the figure to this path; else show interactively.
    """
    car_pos = trajectory["car_positions"]    # (N, 2)
    ball_pos = trajectory["ball_positions"]  # (N, 2)
    goal_scored = trajectory["goal_scored"]
    steps = trajectory["steps"]

    fig, ax = plt.subplots(figsize=(6, 8))

    # --- Field background ---
    field_rect = mpatches.Rectangle(
        (-_FIELD_HALF_X, -_FIELD_HALF_Y),
        2 * _FIELD_HALF_X,
        2 * _FIELD_HALF_Y,
        linewidth=2,
        edgecolor="white",
        facecolor="#2d6a2d",
        zorder=0,
    )
    ax.add_patch(field_rect)

    # Centre circle (~820 uu radius) and halfway line
    ax.add_patch(plt.Circle((0, 0), 820, color="white", fill=False, linewidth=1.0, zorder=1))
    ax.axhline(0, color="white", linewidth=1.0, linestyle="--", zorder=1)

    # Goal boxes: orange (top, y=+5120) and blue (bottom, y=-5120)
    for color_hex, y_base, depth_sign in [
        ("#ff8800", _FIELD_HALF_Y, 1),    # orange goal extends upward
        ("#4444ff", -_FIELD_HALF_Y, -1),  # blue goal extends downward
    ]:
        ax.add_patch(mpatches.Rectangle(
            (-_GOAL_HALF_WIDTH, y_base),
            2 * _GOAL_HALF_WIDTH,
            depth_sign * _GOAL_DEPTH,
            linewidth=1.5,
            edgecolor=color_hex,
            facecolor=color_hex,
            alpha=0.45,
            zorder=1,
        ))

    # --- Trajectories ---
    ax.plot(car_pos[:, 0], car_pos[:, 1],
            color="#00aaff", linewidth=1.5, label="Car", zorder=3, alpha=0.85)
    ax.plot(ball_pos[:, 0], ball_pos[:, 1],
            color="white", linewidth=1.5, label="Ball", zorder=3, alpha=0.85)

    # Start positions (filled circles)
    ax.scatter(*car_pos[0],  color="#00aaff", s=70, zorder=5, marker="o")
    ax.scatter(*ball_pos[0], color="white",   s=70, zorder=5, marker="o")

    # End positions (X markers)
    ax.scatter(*car_pos[-1],  color="#00aaff", s=90, zorder=5, marker="X")
    ax.scatter(*ball_pos[-1], color="white",   s=90, zorder=5, marker="X")

    # --- Labels ---
    goal_text = "GOAL SCORED" if goal_scored else "no goal"
    ax.set_title(f"{title}\n{steps} steps — {goal_text}", color="white", fontsize=11)
    ax.set_xlim(-_FIELD_HALF_X - 300, _FIELD_HALF_X + 300)
    ax.set_ylim(-_FIELD_HALF_Y - 1100, _FIELD_HALF_Y + 1100)
    ax.set_aspect("equal")
    ax.set_xlabel("X (uu)", color="white")
    ax.set_ylabel("Y (uu)  [orange goal ↑]", color="white")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")

    ax.legend(facecolor="#333355", labelcolor="white", loc="upper right")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Trajectory plot saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)


def visualize_best_genome(
    genome_path: str | Path,
    save_path: str | Path | None = None,
) -> None:
    """Load a saved genome .npy file, run one episode, and plot the trajectory.

    Args:
        genome_path: Path to a .npy genome file saved by run_evolution.py.
        save_path: If provided, save the figure here; else show interactively.
    """
    genome_path = Path(genome_path)
    genome = load_genome(genome_path)
    network = genome_to_network(genome)
    print(f"Running episode for genome: {genome_path.name}")
    trajectory = record_episode(network)
    print(f"  steps={trajectory['steps']}  goal_scored={trajectory['goal_scored']}")
    plot_trajectory(trajectory, title=f"Best Genome: {genome_path.name}", save_path=save_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot 2D trajectory of a saved genome.")
    parser.add_argument("--genome", required=True, help="Path to .npy genome file")
    parser.add_argument("--save", default=None, help="Output image path (e.g. out.png)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    visualize_best_genome(args.genome, save_path=args.save)
