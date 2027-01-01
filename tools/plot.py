"""Draw results/sample_efficiency.png from the trial log: python -m tools.plot"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arkanoid_hl import ledger


def main() -> None:
    rows = [r for r in ledger.read() if r.get("per_episode") and r["split"] == "dev" and r["stages"] == "all"]
    steps = [r["cumulative_env_steps"] / 1e6 for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, key, label in zip(axes, ("cleared_mean", "score_mean"), ("Stages cleared (of 8)", "Score"), strict=True):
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
    fig.savefig(ledger.ROOT / "results" / "sample_efficiency.png", dpi=160)


if __name__ == "__main__":
    main()
