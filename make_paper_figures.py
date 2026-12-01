import csv

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 9, "font.family": "serif"})

with open("results/test/significance.csv") as f:
    sig = list(csv.DictReader(f))

names = [r["label"] for r in sig]
mean = np.array([float(r["mean"]) for r in sig]) * 100
low = np.array([float(r["low"]) for r in sig]) * 100
high = np.array([float(r["high"]) for r in sig]) * 100
y = np.arange(len(sig))[::-1]
significant = (low > 0) | (high < 0)

fig, ax = plt.subplots(figsize=(6.3, 2.6))
for is_sig, color in [(True, "black"), (False, "0.6")]:
    m = significant == is_sig
    ax.errorbar(mean[m], y[m], xerr=[mean[m] - low[m], high[m] - mean[m]],
                fmt="o", color=color, capsize=3, markersize=4)
ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
ax.set_yticks(y, names)
ax.set_xlabel("Difference (percentage points), 95% paired-bootstrap interval")
fig.tight_layout()
fig.savefig("figures/significance_paper.pdf")
print("Saved figures/significance_paper.pdf")