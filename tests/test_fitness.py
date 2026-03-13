"""Tests for src/fitness.py."""

import pytest

from src.config import W_BALL_VEL, W_GOAL, W_PROXIMITY, W_TOUCH
from src.fitness import compute_fitness


def _stats(
    goal_scored: bool = False,
    ball_touches: int = 0,
    proximity_sum: float = 0.0,
    ball_vel_goal_sum: float = 0.0,
) -> dict:
    return {
        "goal_scored": goal_scored,
        "steps": 1,
        "ball_touches": ball_touches,
        "proximity_sum": proximity_sum,
        "ball_vel_goal_sum": ball_vel_goal_sum,
    }


def test_all_zeros_no_goal() -> None:
    assert compute_fitness(_stats()) == 0.0


def test_goal_bonus_applied() -> None:
    with_goal = compute_fitness(_stats(goal_scored=True))
    without_goal = compute_fitness(_stats(goal_scored=False))
    assert with_goal - without_goal == pytest.approx(W_GOAL)


def test_proximity_weight() -> None:
    result = compute_fitness(_stats(proximity_sum=3.0))
    assert result == pytest.approx(W_PROXIMITY * 3.0)


def test_touch_weight() -> None:
    result = compute_fitness(_stats(ball_touches=4))
    assert result == pytest.approx(W_TOUCH * 4)


def test_ball_vel_weight() -> None:
    result = compute_fitness(_stats(ball_vel_goal_sum=100.0))
    assert result == pytest.approx(W_BALL_VEL * 100.0)


def test_combined_fitness() -> None:
    stats = _stats(
        goal_scored=True,
        ball_touches=2,
        proximity_sum=5.0,
        ball_vel_goal_sum=50.0,
    )
    expected = (
        W_PROXIMITY * 5.0
        + W_TOUCH * 2
        + W_BALL_VEL * 50.0
        + W_GOAL
    )
    assert compute_fitness(stats) == pytest.approx(expected)


def test_returns_float() -> None:
    result = compute_fitness(_stats(ball_touches=1))
    assert isinstance(result, float)
