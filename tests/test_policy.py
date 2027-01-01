"""Regression cases: each one is a life the policy once lost."""

import ast
from pathlib import Path

import pytest

import arkanoid_hl
from arkanoid_hl.env import ArkanoidEnv
from arkanoid_hl.evaluate import play
from arkanoid_hl.policy import Policy

PACKAGE = Path(arkanoid_hl.__file__).parent


def test_policy_never_imports_the_game():
    for name in ("policy.py", "world.py", "physics.py", "vision.py", "physics_wkeeling.py", "vision_wkeeling.py"):
        for node in ast.walk(ast.parse((PACKAGE / name).read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in ("env", "levels", "env_wkeeling"), name
                assert not node.module.startswith("arkanoid."), name


@pytest.mark.parametrize("power", ["", "E"])
def test_enters_the_gate(power):
    # Trial 7 parked 1px short of the wall with the enlarged paddle and lost the ball.
    env = ArkanoidEnv()
    obs, info = env.reset(0)
    env._power, env._gate = power, True
    policy = Policy()
    while info["cleared"] == 0 and info["frame"] < 1500:
        obs, _, _, _, info = env.step(policy(obs, info["frame"]))
    assert info["cleared"] == 1 and info["lives"] == 3


def test_held_ball_is_released():
    # A caught ball moving with the paddle was once chased as if it were falling.
    env = ArkanoidEnv()
    obs, info = env.reset(0)
    policy = Policy()
    while env._balls[0].held is not None and info["frame"] < 120:
        obs, _, _, _, info = env.step(policy(obs, info["frame"]))
    assert env._balls[0].held is None


@pytest.mark.parametrize("stage", range(1, 9))
def test_clears_each_stage(stage):
    run = play(0, "final", {}, stages=[stage - 1], max_frames=12_000)
    assert run["won"], run


def test_replay_is_deterministic():
    assert play(3, "final", {}, max_frames=3000) == play(3, "final", {}, max_frames=3000)
