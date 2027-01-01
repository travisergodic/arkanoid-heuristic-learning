"""Append-only trial log, and the CSV summary derived from it."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "results" / "trials.jsonl"
SUMMARY = ROOT / "results" / "summary.csv"
COLUMNS = (
    "trial_index", "timestamp", "env", "trial_name", "split", "version", "overrides", "stages", "episodes",
    "env_steps", "cumulative_env_steps", "cumulative_episodes", "score_mean", "score_min",
    "score_max", "cleared_mean", "win_rate", "code_id", "notes",
)  # fmt: skip


def code_id() -> str:
    """Hash of the code that produced a score; works before a commit exists."""
    digest = hashlib.sha256()
    for path in sorted((ROOT / "arkanoid_hl").glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def commit() -> str:
    try:
        cmd = ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        return "none"


def read(path: Path = TRIALS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append(entry: dict, path: Path = TRIALS, summary: Path = SUMMARY) -> dict:
    rows = read(path)
    last = rows[-1] if rows else {"cumulative_env_steps": 0, "cumulative_episodes": 0}
    entry = {
        "trial_index": len(rows),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit(),
        "code_id": code_id(),
        **entry,
        "cumulative_env_steps": last["cumulative_env_steps"] + entry["env_steps"],
        "cumulative_episodes": last["cumulative_episodes"] + entry["episodes"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows([*rows, entry])
    return entry
