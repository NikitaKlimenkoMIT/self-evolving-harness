"""Summarise results/epochs.json and draw the two charts used in the README."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
BEFORE, AFTER, INK, MUTED = "#a9a8a2", "#2a78d6", "#1a1a1a", "#666666"
rows = json.loads((ROOT / "results/epochs.json").read_text())

scores, crashes = defaultdict(list), defaultdict(list)
for r in rows:
    scores[r["part"], r["split"], r["epoch"]].append(r["composite"])
    crashes[r["epoch"]].append(r["terminated"] == "collision")

parts = [(s, p) for s in ("train", "test")
         for p in dict.fromkeys(r["part"] for r in rows if r["split"] == s)]


def mean(v):
    return sum(v) / len(v)


print(f"{'part':16s} {'split':6s} {'before':>7s} {'after':>7s}")
for split, part in parts:
    print(f"{part:16s} {split:6s} {mean(scores[part, split, 0]):7.3f} "
          f"{mean(scores[part, split, 6]):7.3f}")
for split in ("train", "test"):
    b, a = (mean([mean(scores[p, s, e]) for s, p in parts if s == split]) for e in (0, 6))
    print(f"{split} mean {b:.3f} -> {a:.3f} ({a / b - 1:+.0%})")
b, a = (mean([mean(scores[p, s, e]) for s, p in parts if s == "train" and p != "interior_cross"])
        for e in (0, 6))
print(f"train mean without interior_cross {b:.3f} -> {a:.3f} ({a / b - 1:+.0%})")
print("collisions", {e: f"{sum(c)}/{len(c)}" for e, c in crashes.items()})

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK})
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1, 1.5])

epochs = sorted(crashes)
rate = [100 * mean(crashes[e]) for e in epochs]
left.plot(epochs, rate, color=AFTER, lw=2, marker="o")
for e, offset in ((0, (-6, 24)), (6, (9, -4))):
    left.annotate(f"{sum(crashes[e])} of {len(crashes[e])}", (e, rate[e]), xytext=offset,
                  textcoords="offset points", fontweight="bold")
left.set(xlim=(-0.3, 7.5), ylim=(-4, 100), xticks=epochs,
         xlabel="round", ylabel="% of runs")
left.set_title("Runs that crashed, by round", loc="left", fontweight="bold")

for i, (split, part) in enumerate(parts):
    y = -i - (0.7 if split == "test" else 0)
    b, a = scores[part, split, 0], scores[part, split, 6]
    right.plot([mean(b), mean(a)], [y, y], color="#d8d7d2", lw=3, zorder=1)
    for v, c in ((b, BEFORE), (a, AFTER)):
        right.scatter(v, [y] * len(v), s=16, color=c, alpha=0.55, zorder=2)
        right.scatter([mean(v)], [y], s=75, color=c, zorder=3)
right.set_yticks([-i - (0.7 if s == "test" else 0) for i, (s, _) in enumerate(parts)],
                 [f"{p.replace('_', ' ')}  ({'training' if s == 'train' else 'held-out'})"
                  for s, p in parts])
right.tick_params(axis="y", length=0)
right.set(xlim=(0, 0.28), xlabel="score (large dot = average, small dots = each run)")
right.set_title("Score per part, first vs last harness", loc="left", fontweight="bold")
right.scatter([], [], s=75, color=BEFORE, label="round 0: plain prompt")
right.scatter([], [], s=75, color=AFTER, label="round 6: procedure + tools")
right.legend(frameon=False, loc="upper right", fontsize=10)
fig.tight_layout(w_pad=3)
fig.savefig(ROOT / "docs/assets/results.png", dpi=150)

# Baseline vs harness, averaged over parts. Dots are the two repeats of the whole set.
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
for ax, split, title in ((axes[0], "train", "Score: 5 training parts"),
                         (axes[1], "test", "Score: 4 held-out parts")):
    repeats = [[mean([r["composite"] for r in rows
                      if (r["split"], r["epoch"], r["seed"]) == (split, e, seed)])
                for seed in (0, 1)] for e in (0, 6)]
    heights = [mean(v) for v in repeats]
    ax.bar([0, 1], heights, width=0.6, color=[BEFORE, AFTER])
    for x, (h, v) in enumerate(zip(heights, repeats, strict=True)):
        ax.scatter([x - 0.08, x + 0.08], v, s=26, color=INK, zorder=3)
        ax.text(x, h / 2, f"{h:.3f}", ha="center", va="center", color="white", fontsize=16,
                fontweight="bold")
    ax.text(0.5, 0.118, f"{heights[1] / heights[0] - 1:+.0%}", ha="center", color=AFTER,
            fontsize=17, fontweight="bold")
    ax.set(ylim=(0, 0.13), yticks=[0, 0.05, 0.1])
    ax.set_title(title, loc="left", fontweight="bold")
ax = axes[2]
heights = [100 * mean(crashes[e]) for e in (0, 6)]
ax.bar([0, 1], heights, width=0.6, color=[BEFORE, AFTER])
for x, h in enumerate(heights):
    ax.text(x, h + 3, f"{h:.0f}%", ha="center", fontsize=16, fontweight="bold")
ax.set(ylim=(0, 108), yticks=[0, 50, 100])
ax.set_title("Runs that crashed", loc="left", fontweight="bold")
for ax in axes:
    ax.set_xticks([0, 1], ["baseline", "with harness"], fontsize=12, color=INK)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", color="#e4e3df")
    ax.set_axisbelow(True)
fig.tight_layout(w_pad=3)
fig.savefig(ROOT / "docs/assets/baseline_vs_harness.png", dpi=150)
