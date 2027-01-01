"""Fetch the third-party game at a pinned commit: python -m tools.setup_wkeeling

Its code is MIT. Most of its graphics come from the original arcade game, so they are
downloaded on demand and never committed here.
"""

import subprocess

from arkanoid_hl.env_wkeeling import COMMIT, GAME_DIR, URL


def main() -> None:
    if not GAME_DIR.exists():
        GAME_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", "-q", URL, str(GAME_DIR)])
    subprocess.check_call(["git", "-C", str(GAME_DIR), "checkout", "-q", COMMIT])
    print(f"ready: {GAME_DIR} at {COMMIT[:10]}")


if __name__ == "__main__":
    main()
