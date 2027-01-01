"""Record one seeded game as MP4 (needs ffmpeg). Look at failures before editing code.

python -m tools.replay --seed 3 --out runs/seed3.mp4 --start 8000 --frames 1200
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from arkanoid_hl.evaluate import GAMES
from arkanoid_hl.policy import VERSIONS, Policy


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", default="house", choices=[*GAMES])
    p.add_argument("--version", default="final", choices=[*VERSIONS])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--frames", type=int, default=108_000)
    p.add_argument("--speed", type=int, default=1, help="keep every Nth frame")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    make, vision, _ = GAMES[a.game]
    env, policy = make(), Policy(a.version, vision)
    obs, info = env.reset(a.seed)
    height, width, _ = obs.shape
    scale = 1 if width > 400 else 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-r", "60", "-i", "-", "-vf", f"scale=iw*{scale}:ih*{scale}:flags=neighbor",
           "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(a.out)]  # fmt: skip
    done = cut = False
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        while not (done or cut) and info["frame"] < a.start + a.frames:
            if info["frame"] >= a.start and info["frame"] % a.speed == 0:
                video.stdin.write(obs.tobytes())
            obs, _, done, cut, info = env.step(policy(obs, info["frame"]))
    print(a.out, info)


if __name__ == "__main__":
    main()
