"""Frame-by-frame wrapper around github.com/wkeeling/arkanoid, a game we did not write.

The game's own code runs unmodified. This file only replaces its outer loop: it has no
window or clock, feeds key events from actions, and returns the 800x600 screen.
Same interface as env.ArkanoidEnv. Run `python -m tools.setup_wkeeling` once first.
"""

from __future__ import annotations

import importlib
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np

URL = "https://github.com/wkeeling/arkanoid.git"
COMMIT = "7e0e876cd034ebd62890e65352c7ef0b12b45df5"
GAME_DIR = Path(__file__).resolve().parents[1] / "third_party" / "wkeeling-arkanoid"
ENV_VERSION = "wkeeling-v2"  # v1 let class-level state leak from one game into the next
WIDTH, HEIGHT = 600, 800
ROUNDS = 5
MAX_FRAMES = 108_000
# NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE -> (direction, space held)
KEYS = ((0, False), (0, True), (1, False), (-1, False), (1, True), (-1, True))


def _load():
    if not GAME_DIR.exists():
        raise FileNotFoundError("run `python -m tools.setup_wkeeling` first")
    os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    if str(GAME_DIR) not in sys.path:
        sys.path.insert(0, str(GAME_DIR))
    logging.getLogger("arkanoid").setLevel(logging.ERROR)
    # The game keeps state on classes and modules, so each game gets a fresh import.
    for name in [m for m in sys.modules if m.split(".")[0] == "arkanoid"]:
        del sys.modules[name]
    return importlib.import_module("arkanoid.game"), importlib.import_module("arkanoid.event").receiver


class WkeelingEnv:
    """One game at a time per process: the original keeps its state in module globals."""

    def __init__(self, stages: list[int] | None = None, max_frames: int = MAX_FRAMES):
        self._stages = list(range(ROUNDS)) if stages is None else list(stages)
        self._max_frames = max_frames

    def reset(self, seed: int = 0) -> tuple[np.ndarray, dict]:
        self._mod, self._receiver = _load()
        pg = self._mod.pygame
        random.seed(seed)  # the game draws from the global generator
        self._screen = pg.display.set_mode((WIDTH, HEIGHT))
        self._pixels = np.zeros((HEIGHT, WIDTH), np.uint32)
        self._screen.fill((0, 0, 0))
        number = self._stages[0] + 1
        module = importlib.import_module(f"arkanoid.rounds.round{number}")
        self._game = self._mod.Game(round_class=getattr(module, f"Round{number}"))
        self._round, self._cleared, self._frame = self._game.round, 0, 0
        self._direction, self._space = 0, False
        self._won = False
        return self._obs(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        before = self._game.score
        self._press(*KEYS[action])
        self._game.update()
        self._frame += 1
        finished = self._game.round.complete
        if self._game.round is not self._round:
            self._cleared, self._round = self._cleared + 1, self._game.round
        elif finished and self._cleared == len(self._stages) - 1:
            self._cleared, self._won = self._cleared + 1, True
        done = self._won or self._game.over
        cut = not done and self._frame >= self._max_frames
        return self._obs(), float(self._game.score - before), done, cut, self._info()

    def _press(self, direction: int, space: bool) -> None:
        pg = self._mod.pygame
        names = {1: pg.K_RIGHT, -1: pg.K_LEFT}
        # Re-press a held arrow every frame: the game forgets held keys between rounds.
        if self._direction:
            self._send(pg.KEYUP, names[self._direction])
        if direction:
            self._send(pg.KEYDOWN, names[direction])
        if self._space and not space:
            self._send(pg.KEYUP, pg.K_SPACE)  # the game acts when space is let go
        self._direction, self._space = direction, space

    def _send(self, kind: int, key: int) -> None:
        event = self._mod.pygame.event.Event(kind, key=key)
        for handler in list(self._receiver._handlers[kind]):
            handler(event)

    def _obs(self) -> np.ndarray:
        """The screen as RGB. The buffer is reused: copy it to keep it past the next step."""
        np.copyto(self._pixels, self._mod.pygame.surfarray.pixels2d(self._screen).T)
        return self._pixels.view(np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, 2::-1]  # BGRA to RGB

    def _info(self) -> dict:
        """Bookkeeping for the evaluator. Policies never receive it."""
        g = self._game
        return {
            "score": g.score, "lives": 0 if g.over and not self._won else g.lives,
            "cleared": self._cleared, "won": self._won, "frame": self._frame,
            "bricks": sum(1 for b in g.round.bricks if b.visible),
        }  # fmt: skip
