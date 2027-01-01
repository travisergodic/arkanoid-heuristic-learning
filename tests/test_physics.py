"""The pixel-built ball model must predict the real game when nothing interferes."""

import numpy as np

from arkanoid_hl.env import ArkanoidEnv, Ball
from arkanoid_hl.physics import CONTACT_Y, flatten, launch, trace
from arkanoid_hl.vision import Vision


def test_trace_predicts_landing():
    errors = []
    for stage in range(8):
        for k in range(6):
            for x in (30.0, 77.0, 140.0):
                env = ArkanoidEnv(stages=[stage])
                obs, _ = env.reset(0)
                env._rng.random = lambda: 0.99  # no enemies, no capsules
                vx, vy = launch(3.0, k)
                env._speed, env._hits = 3.0, -10_000
                env._balls = [Ball(x, CONTACT_Y - 1, vx, vy)]
                out = trace(x, CONTACT_Y - 1, vx, vy, flatten(Vision()(obs).bricks))
                if out.t >= 500:
                    continue
                env._px = 24.0 if out.x > 96 else 168.0  # keep out of the way
                left = env._left
                for _ in range(600):
                    env.step(0)
                    if env._balls[0].vy > 0 and env._balls[0].y >= CONTACT_Y:
                        break
                errors.append(abs(env._balls[0].x - out.x))
                assert env._left <= left
    assert len(errors) > 100
    assert np.quantile(errors, 0.9) < 3, np.quantile(errors, [0.5, 0.9, 1])
