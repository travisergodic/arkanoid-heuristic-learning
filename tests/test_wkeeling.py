"""The second game. Needs `python -m tools.setup_wkeeling`; tests may look inside the game."""

import random

import pytest

from arkanoid_hl.env_wkeeling import GAME_DIR, WkeelingEnv
from arkanoid_hl.evaluate import play
from arkanoid_hl.policy import Policy
from arkanoid_hl.vision_wkeeling import WkeelingVision

pytestmark = pytest.mark.skipif(not GAME_DIR.exists(), reason="wkeeling game not installed")


def follow(stage, seed, frames):
    """Follow the ball loosely and yield what the detector and the game each say."""
    rng = random.Random(seed)
    env, vision = WkeelingEnv(stages=[stage], max_frames=frames), WkeelingVision()
    obs, _ = env.reset(seed)
    done = cut = False
    offset = 0.0
    while not (done or cut):
        scene = vision(obs)
        yield scene, env._game
        if rng.random() < 0.005:
            offset = rng.uniform(-scene.half, scene.half)
        x = scene.balls[0][0] + offset if scene.balls else 300
        action = 0 if abs(x - scene.paddle) < 6 else 2 if x > scene.paddle else 3
        obs, _, done, cut, _ = env.step(action)


@pytest.mark.parametrize("stage", range(5))
def test_detector_matches_game(stage):
    frames = ball_ok = paddle_ok = bricks_ok = 0
    for n, (scene, game) in enumerate(follow(stage, stage, 2500)):
        balls = [b for b in game.balls if b.visible]
        if n < 400 or len(balls) != 1:  # the round is still being introduced
            continue
        frames += 1
        x, y = balls[0].rect.x + 5, balls[0].rect.y + 5
        ball_ok += any(abs(x - a) <= 2 and abs(y - b) <= 2 for a, b in scene.balls)
        paddle_ok += abs(scene.paddle - game.paddle.rect.x - game.paddle.rect.width / 2) <= 2
        bricks_ok += (scene.bricks > 0).sum() == sum(b.visible for b in game.round.bricks)
    assert frames > 300
    assert ball_ok / frames > 0.95 and paddle_ok / frames > 0.97 and bricks_ok / frames > 0.95


def test_games_do_not_leak_into_each_other():
    # Env v1 reused the game's classes, so a seed replayed differently after another game.
    first = play(7, "final", {}, max_frames=2500, game="wkeeling")
    play(3, "final", {}, max_frames=900, game="wkeeling")
    assert play(7, "final", {}, max_frames=2500, game="wkeeling") == first


def longest_hold(seed):
    """Most consecutive frames a caught ball rests on the paddle, after the round intro."""
    env, policy = WkeelingEnv(max_frames=3000), Policy("final", WkeelingVision)
    obs, info = env.reset(seed)
    done = cut = False
    longest = 0
    while not (done or cut):
        action = policy(obs, info["frame"])
        if info["frame"] > 400:
            longest = max([longest, *(t.still for t in policy._tracks)])
        obs, _, done, cut, info = env.step(action)
    return longest


def test_caught_ball_is_released():
    # Fire acts when the button goes up: holding it kept a caught ball for 20,000 frames.
    holds = []
    for seed in range(12):  # which seeds drop a catch capsule depends on the play
        holds.append(longest_hold(seed))
        if max(holds) > 5:
            break
    assert 5 < max(holds) < 60, holds


@pytest.mark.parametrize("stage", [0, 1, 3, 4])
def test_clears_stage(stage):
    run = play(0, "final", {}, stages=[stage], max_frames=20_000, game="wkeeling")
    assert run["won"], run
