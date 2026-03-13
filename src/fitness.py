"""Layered fitness function for the goal-scoring scenario.

Fitness is a weighted sum of four components derived from episode statistics
returned by GoalScoringEnv.run_episode():

  F = W_PROXIMITY   * proximity_sum
    + W_TOUCH        * ball_touches
    + W_BALL_VEL     * ball_vel_goal_sum
    + W_GOAL         * (1 if goal_scored else 0)

Default weights are defined in config.py but can be overridden per-call.
"""

from src.config import W_BALL_VEL, W_GOAL, W_PROXIMITY, W_TOUCH


def compute_fitness(
    episode_stats: dict,
    w_proximity: float = W_PROXIMITY,
    w_touch: float = W_TOUCH,
    w_ball_vel: float = W_BALL_VEL,
    w_goal: float = W_GOAL,
) -> float:
    """Compute scalar fitness from one episode's statistics.

    Args:
        episode_stats: dict returned by GoalScoringEnv.run_episode(), with keys:
            goal_scored (bool)        – True if the agent scored.
            ball_touches (int)        – Total ball touches in the episode.
            proximity_sum (float)     – Sum of 1/(dist_to_ball + 1) per step.
            ball_vel_goal_sum (float) – Sum of positive ball-y-velocity per step.
        w_proximity: Weight for proximity component. Defaults to W_PROXIMITY.
        w_touch: Weight for ball-touch component. Defaults to W_TOUCH.
        w_ball_vel: Weight for ball-velocity-toward-goal component. Defaults to W_BALL_VEL.
        w_goal: Bonus weight awarded when a goal is scored. Defaults to W_GOAL.

    Returns:
        Scalar fitness value (higher is better).
    """
    goal_bonus = w_goal if episode_stats["goal_scored"] else 0.0
    return (
        w_proximity * episode_stats["proximity_sum"]
        + w_touch * episode_stats["ball_touches"]
        + w_ball_vel * episode_stats["ball_vel_goal_sum"]
        + goal_bonus
    )
