"""Plot paired measurements from the three published aggregate tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = out = Path(sys.argv[1])


def read(name):
    with (out / name).open(newline="") as f:
        return list(csv.DictReader(f))


pts = {(r["task"], r["model"]): r for r in read("main.csv")}
bounds = {(r["task"], r["model"], r["metric"]): r for r in read("bounds.csv")}
mark = {(r["task"], r["model"]): r for r in read("punctuation.csv")}
tasks = ["flickr", "coco", "mars", "vatex", "msrvtt", "msvd"]
models = ["gemma", "qwen"]
colors = ["#007E75", "#6541AD"]
ink = "#162D43"
muted = "#526880"
pale = "#dae3eb"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "font.size": 10,
        "xtick.color": muted,
        "ytick.color": muted,
        "pdf.fonttype": 42,
    }
)
fig = plt.figure(figsize=(12.7, 6.45))
fig.text(0.036, 0.914, "One verb, two ways to measure change", weight="bold", fontsize=19)
fig.text(
    0.036,
    0.855,
    "Text-to-image and text-to-video retrieval   /   Fixed gallery within each model and task",
    fontsize=11,
    color=muted,
)
for j, name in enumerate(["EmbeddingGemma 2", "Qwen3-VL-Embedding-2B"]):
    fig.text(
        0.747, 0.915 - 0.052 * j, ["●  ", "◆  "][j] + name, fontsize=11, color=colors[j], weight="bold"
    )
axes = []
for x, w, t in [
    (0.213, 0.31, "Queries with a top-10 replacement"),
    (0.608, 0.315, "Mean change in nDCG@10"),
]:
    fig.text(x, 0.77, t, weight="bold", fontsize=11.5)
    ax = fig.add_axes((x, 0.21, w, 0.52))
    ax.set_ylim(5.5, -0.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=pale, lw=0.75)
    ax.tick_params(length=0, pad=8)
    for j in range(5):
        ax.axhline(j + 0.5, color=pale, lw=0.7)
    axes.append(ax)
axes[0].set_xlim(0, 1.06)
axes[0].set_xticks([0, 0.25, 0.50, 0.75, 1])
axes[0].xaxis.set_major_formatter(PercentFormatter(1, 0))
limit = max(
    0.035,
    1.2
    * max(abs(float(r[c])) for r in bounds.values() if r["metric"] == "P2_delta" for c in ("lo", "hi")),
)
axes[1].set_xlim(-limit, limit)
axes[1].set_xticks([-0.03, -0.015, 0, 0.015, 0.03])
axes[1].axvline(0, color="#8597A6", lw=1.2)
for i, k in enumerate(tasks):
    label = pts[k, "gemma"]["dataset"]
    y = 0.73 - 0.52 * (i + 0.5) / 6
    fig.text(0.036, y + 0.002, label, fontsize=11, weight="bold")
    fig.text(
        0.036,
        y - 0.029,
        {"coco": "Identify → Retrieve", "mars": "Retrieve → Find"}.get(k, "Find → Retrieve"),
        color=muted,
        fontsize=9.4,
    )
    for j, model in enumerate(models):
        if (k, model) not in pts:
            continue
        pos = i + [-0.17, 0.17][j]
        for idx, measure in enumerate(["P2_changed", "P2_delta"]):
            ax = axes[idx]
            r = bounds[k, model, measure]
            avg, lo, hi = (float(r[z]) for z in ["mean", "lo", "hi"])
            ax.errorbar(
                avg,
                pos,
                xerr=[[avg - lo], [hi - avg]],
                fmt=["o", "D"][j],
                color=colors[j],
                ms=5.5,
                capsize=2.7,
                lw=1.6,
            )
            left = (idx == 0 and hi > 0.82) or (idx == 1 and hi > 0.014)
            v = lo if left else hi
            ax.annotate(
                f"{avg:.1%}" if idx == 0 else f"{avg:+.5f}",
                (v, pos),
                xytext=(-7 if left else 7, 0),
                textcoords="offset points",
                va="center",
                ha="right" if left else "left",
                fontsize=9,
                weight="bold",
                color=colors[j],
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
            )
fig.text(
    0.036,
    0.093,
    "A replacement means that at least one candidate enters the top ten. Reordering the same items does not count.",
    fontsize=10,
    color=muted,
)
fig.text(
    0.036,
    0.05,
    "Intervals use 10,000 paired cluster bootstrap draws per task. Membership alone cannot establish a change in relevance.",
    fontsize=10,
    color=muted,
)
for ext in ("png", "pdf"):
    fig.savefig(out / ("retrieval." + ext), dpi=144)
