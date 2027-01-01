"""Detections must agree with the simulator's true state (tests may look inside)."""

import random

import numpy as np

from arkanoid_hl.env import ArkanoidEnv
from arkanoid_hl.vision import Vision
from arkanoid_hl.world import EMPTY, HARD, SOFT, SOLID

KINDS = {".": EMPTY, "S": HARD, "G": SOLID}


def test_detector_matches_simulator():
    rng = random.Random(0)
    seen = {"capsule": 0, "enemy": 0, "gate": 0}
    for seed in range(12):
        env = ArkanoidEnv(stages=[seed % 8, (seed + 1) % 8])
        vision = Vision()
        obs, _ = env.reset(seed)
        for frame in range(1500):
            s = vision(obs)
            truth = np.array([[KINDS.get(k, SOFT) for k in row] for row in env._grid])
            for r, c in np.argwhere(s.bricks != truth):  # only right behind a capsule
                x, y, _ = env._capsule
                assert abs(x - (16 + 16 * c)) < 15 and abs(y - (28 + 8 * r)) < 8
            assert abs(s.paddle - env._px) <= 0.5 and s.half == env._half
            if len(env._balls) == 1 and 8 < env._balls[0].y < 228:
                ball = env._balls[0]
                assert abs(s.balls[0][0] - ball.x) <= 0.51 and abs(s.balls[0][1] - ball.y) <= 0.51
            if env._capsule and 16 < env._capsule[1] < 200:
                seen["capsule"] += 1
                assert s.capsule[0] == env._capsule[2]
                assert abs(s.capsule[1] - env._capsule[0]) <= 2.5  # a ball may cover an edge
            assert s.gate == env._gate
            seen["gate"] += s.gate
            inside = [e for e in env._enemies if 20 < e[1] < 200]
            seen["enemy"] += len(inside)
            assert len(s.enemies) >= (1 if inside else 0)
            if frame == 400:  # exercise every capsule without waiting for luck
                env._capsule = [60.0, 40.0, "SCLEDBP"[seed % 7]]
            # Follow the ball so episodes last, with a little noise.
            if env._gate and frame > 700:
                env._gate = False  # seen enough; stay on this stage
            x = env._balls[0].x if env._balls else env._px
            act = 1 if rng.random() < 0.1 else (2 if x > env._px + 2 else 3 if x < env._px - 2 else 0)
            if env._capsule and env._capsule[2] == "B":
                act = 2 if env._capsule[0] > env._px else 3
            obs, _, done, _, _ = env.step(act)
            if done:
                break
    assert all(seen.values()), seen
