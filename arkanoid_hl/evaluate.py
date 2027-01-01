"""Play fixed seeds, print what happened, and log the trial.

python -m arkanoid_hl.evaluate --version final --split dev --name my_idea --notes "why"
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean

from . import env as house
from . import env_wkeeling as wkeeling
from . import ledger
from .policy import VERSIONS, Policy
from .vision import Vision
from .vision_wkeeling import WkeelingVision

MAX_FRAMES = house.MAX_FRAMES
GAMES = {
    "house": (house.ArkanoidEnv, Vision, house.ENV_VERSION),
    "wkeeling": (wkeeling.WkeelingEnv, WkeelingVision, wkeeling.ENV_VERSION),
}
SPLITS = {"dev": range(0, 20), "holdout": range(1000, 1050)}


def play(seed: int, version: str, overrides: dict, stages=None, max_frames=MAX_FRAMES, game="house") -> dict:
    make, vision, _ = GAMES[game]
    env = make(stages=stages, max_frames=max_frames)
    policy = Policy(version, vision, **overrides)
    obs, info = env.reset(seed=seed)
    done = cut = False
    deaths, clears = [], []
    while not (done or cut):
        before = info
        obs, _, done, cut, info = env.step(policy(obs, info["frame"]))
        if info["lives"] < before["lives"]:
            deaths.append([info["cleared"] + 1, info["frame"]])
        if info["cleared"] > before["cleared"]:
            clears.append(info["frame"])
    return {"seed": seed, **info, "timeout": cut, "deaths": deaths, "clears": clears}


def evaluate(version, overrides, seeds, stages=None, max_frames=MAX_FRAMES, game="house") -> list[dict]:
    job = partial(play, version=version, overrides=overrides, stages=stages, max_frames=max_frames, game=game)
    with ProcessPoolExecutor() as pool:
        return list(pool.map(job, seeds))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", default="house", choices=[*GAMES])
    p.add_argument("--version", default="final", choices=[*VERSIONS])
    p.add_argument("--set", default="{}", help='JSON config overrides, e.g. {"lead": 2}')
    p.add_argument("--split", default="dev", choices=[*SPLITS])
    p.add_argument("--episodes", type=int, help="use only the first N seeds of the split")
    p.add_argument("--stage", type=int, help="play a single stage (1-8) in isolation")
    p.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    p.add_argument("--name", required=True)
    p.add_argument("--notes", default="")
    a = p.parse_args()

    overrides = json.loads(a.set)
    if a.split != "dev" and overrides:
        p.error("holdout is for frozen versions only; tune on dev")
    seeds = SPLITS[a.split][: a.episodes]
    stages = [a.stage - 1] if a.stage else None
    runs = evaluate(a.version, overrides, seeds, stages, a.max_frames, a.game)
    for r in runs:
        end = "WIN" if r["won"] else "timeout" if r["timeout"] else "dead"
        print(f"{r['seed']:5d} {end:8s}cleared={r['cleared']} score={r['score']:7d} "
              f"frames={r['frame']:6d} left={r['bricks']:3d} deaths={r['deaths']}")  # fmt: skip
    scores = [r["score"] for r in runs]
    row = ledger.append({
        "env": GAMES[a.game][2], "trial_name": a.name, "split": a.split, "version": a.version,
        "overrides": overrides, "stages": a.stage or "all", "episodes": len(runs),
        "env_steps": sum(r["frame"] for r in runs), "score_mean": round(mean(scores), 1),
        "score_min": min(scores), "score_max": max(scores),
        "cleared_mean": round(mean(r["cleared"] for r in runs), 3),
        "win_rate": round(mean(r["won"] for r in runs), 3),
        "notes": a.notes, "per_episode": runs,
    })  # fmt: skip
    print({k: row[k] for k in ("trial_index", "score_mean", "cleared_mean", "win_rate", "env_steps")})


if __name__ == "__main__":
    main()
