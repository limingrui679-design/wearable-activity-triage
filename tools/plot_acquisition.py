"""Draw the public acquisition comparison from the stored test-window counts."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

root = Path(__file__).resolve().parents[1]
with (root / "results/acquisition.csv").open() as stream:
    rows = list(csv.DictReader(stream))
learned = [r for r in rows if r["selector"] == "learned_gain"]
margin = [r for r in rows if r["selector"] == "matched_margin"]
diffs = [int(a["correct"]) - int(b["correct"]) for a, b in zip(learned, margin)]
fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
fig.set_facecolor("#f6f6ef")
ax.set_facecolor("#f6f6ef")
ax.axhline(0, color="#526461", linewidth=0.9)
bars = ax.bar(
    [r["training_budget"] + "%" for r in learned],
    diffs,
    width=0.52,
    color=["#176153" if d >= 0 else "#a0432c" for d in diffs],
    zorder=3,
)
ax.bar_label(bars, labels=[f"{d:+d}" if d else "0" for d in diffs], padding=3)
ax.set_ylim(-19, 19)
ax.set_title(
    "Extra correct windows with learned sensor routing",
    loc="left",
    weight="bold",
    pad=10,
)
ax.set_xlabel("Training sensor budget · matched test calls within each person")
ax.set_ylabel("Difference in count")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.grid(axis="y", alpha=0.15)
ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
fig.savefig(root / "results/acquisition.png", dpi=165)
