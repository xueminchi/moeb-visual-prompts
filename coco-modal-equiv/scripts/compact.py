"""Compact descriptive contrast for the issue, with four matched phrasings per image."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
figdir = root / "figures"
figdir.mkdir(parents=True, exist_ok=True)


def read(name):
    with (root / "results" / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


scores = {(v["task"], v["arm"]): float(v["ndcg10"]) for v in read("conditions")}
paired = {r["task"]: r for r in read("secondary") if r["contrast"] == "S-G mean4"}
matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
fig = plt.figure(figsize=(8.25, 3.7), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 825)
ax.set_ylim(370, 0)
ax.axis("off")
ink = "#142B3E"
muted = "#415a6c"
grid = "#D8E1E6"
blue = "#006D76"
rust = "#9D4615"


def label(x, y, s, size=10.6, c=ink, weight="normal", ha="left"):
    ax.text(x, y, s, va="center", ha=ha, fontsize=size, color=c, fontweight=weight)


def fmt(v):
    return f"{v:+.2f}".replace("-", "−")


def point(x):
    return 532 + 108 * x


label(20, 27, "What changes when we add “spoken”?", 16.9, ink, "bold")
label(
    20,
    58,
    "EmbeddingGemma 2   /   120 matched image queries   /   nDCG@10 on a 0–100 scale",
    10.8,
    muted,
)
ax.axhline(81, 0.024, 0.976, color=grid, lw=0.85)
label(20, 108, "Target", 10, muted, "bold")
for x, name in [(199, "Default"), (270, "caption"), (408, "spoken caption")]:
    label(x, 108, name, 9.4, muted if x == 199 else blue, "bold", "right")
label(615, 108, "Change from adding “spoken”", 10, rust, "bold", "center")
for mark in [-0.5, 0, 0.5, 1]:
    x = point(mark)
    ax.plot(
        [x, x], [146, 279], color=ink if mark == 0 else grid, lw=0.9 if mark == 0 else 0.55, zorder=0
    )
    label(
        x, 133, ("0" if mark == 0 else f"{mark:+g}").replace("-", "−"), 8.4, muted, "normal", "center"
    )
label(805, 133, "Points [95% CI]", 9, muted, "normal", "right")
for i, (key, name) in enumerate([("i2t", "Text"), ("i2a_h", "Human speech"), ("i2a_s", "TTS speech")]):
    y = 166 + i * 46
    row = paired[key]
    g, s = [sum(scores[key, f"{p}{j}"] for j in range(1, 5)) / 4 for p in "GS"]
    delta, lo, hi = [float(row[n]) for n in ["delta_pp", "ci_lo", "ci_hi"]]
    assert abs((s - g) - delta) < 1e-7
    label(20, y, name, 10.1, ink, "bold" if i else "normal")
    for x, v in [(199, scores[key, "D"]), (270, g), (408, s)]:
        label(x, y, f"{v:.2f}", 10.6, ink if x == 199 else blue, "normal", "right")
    ax.plot([point(lo), point(hi)], [y, y], color=rust, marker="|", ms=7, lw=1.65)
    ax.scatter(point(delta), y, s=42, edgecolor="white", facecolor=rust, lw=0.7, zorder=4)
    label(805, y, fmt(delta) + " [" + fmt(lo) + ", " + fmt(hi) + "]", 9.25, rust, "bold", "right")
ax.axhline(290, 0.024, 0.976, color=grid, lw=0.85)
label(
    20,
    313,
    "Each caption column averages four matched prompts. The default is “search result”.",
    10,
    muted,
)
label(
    20,
    337,
    "Intervals resample the same images across prompts with fixed galleries. TTS is synthetic speech.",
    9.6,
    muted,
)
for ext in ["png", "pdf"]:
    fig.savefig(figdir / ("spoken_pairs." + ext), dpi=196)
