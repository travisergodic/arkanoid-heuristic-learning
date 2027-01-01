"""Draw one learning curve per game from the trial log: python -m tools.plot"""

from itertools import accumulate

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arkanoid_hl import ledger


def draw(version: str, stages: int, name: str) -> None:
    trials = [r for r in ledger.read() if r.get("env", "arkanoid-hl-v1") == version]
    total = accumulate(r["env_steps"] / 1e6 for r in trials)
    shown = [(r, t) for r, t in zip(trials, total, strict=True)
             if r.get("per_episode") and r["split"] == "dev" and r["stages"] == "all"]  # fmt: skip
    rows, steps = zip(*shown, strict=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    titles = f"Stages cleared (of {stages})", "Score"
    for ax, key, label in zip(axes, ("cleared_mean", "score_mean"), titles, strict=True):
        values = [r[key] for r in rows]
        best = [max(values[: i + 1]) for i in range(len(values))]
        ax.step(steps, best, where="post", color="#2a78d6", lw=2, label="Best so far")
        ax.scatter(steps, values, s=26, color="#52514e", zorder=3, label="Trial mean")
        ax.set_ylim(0)
        ax.set_xlabel("Cumulative environment frames (millions)")
        ax.set_title(label, loc="left", fontsize=11)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.savefig(ledger.ROOT / "results" / name, dpi=160)


def main() -> None:
    draw("arkanoid-hl-v1", 8, "sample_efficiency.png")
    draw("wkeeling-v1", 5, "sample_efficiency_wkeeling.png")


if __name__ == "__main__":
    main()
