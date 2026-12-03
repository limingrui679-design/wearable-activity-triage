"""Plot held-out recognition accuracy against second-sensor feature use."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "results/sensor-budget.csv").open() as stream:
    records = list(csv.DictReader(stream))
fig, ax = plt.subplots(figsize=(8.0, 3.8), layout="constrained")
for policy, label, color, marker in [
    ("margin_gate", "Use the gyroscope on uncertain windows", "#08676a", "o"),
    ("hash_matched", "Same number of windows, chosen by hash", "#a34c14", "s"),
]:
    rows = [r for r in records if r["policy"] == policy]
    ax.plot(
        [100 * float(r["gyro_share"]) for r in rows],
        [100 * float(r["participant_macro_accuracy"]) for r in rows],
        color=color,
        marker=marker,
        label=label,
        linewidth=2.1,
    )
ax.set_xlabel("Test windows using gyroscope features (%)")
ax.set_ylabel("Participant-averaged accuracy (%)")
ax.grid(axis="y", alpha=0.17)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(ROOT / "results/sensor-budget.png", dpi=160)
