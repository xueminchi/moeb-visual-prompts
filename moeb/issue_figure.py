"""Plot the task instruction against the empty instruction slot on the same queries."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

folder = out = Path(sys.argv[1])


def read(name):
    with (folder / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


interval = {(v["model"], v["task"], v["metric"]): v for v in read("bounds.csv")}
specs = {
    "gemma": ("EmbeddingGemma 2", "#007469", "o"),
    "qwen": ("Qwen3-VL-Embedding-2B", "#673CB3", "D"),
}
positions = {
    "gemma": dict(
        flickr=(0, 18), vatex=(-11, 0), coco=(-12, 0), mars=(11, 0), msvd=(-21, -1), msrvtt=(-11, 0)
    ),
    "qwen": dict(
        flickr=(11, 0), vatex=(12, 1), coco=(-11, 6), mars=(12, 0), msvd=(-12, -6), msrvtt=(11, 1)
    ),
}
ink = "#192E45"
muted = "#465F79"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "font.size": 10.5,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "pdf.fonttype": 42,
    }
)
fig, ax = plt.subplots(figsize=(11, 6.6))
fig.subplots_adjust(left=0.10, right=0.97, top=0.78, bottom=0.245)
fig.text(0.043, 0.919, "Does a larger embedding shift improve retrieval?", weight="bold", fontsize=18)
fig.text(
    0.043,
    0.863,
    "Task instruction vs. an empty instruction slot    /    3 image and 3 video retrieval tasks    /    Fixed gallery per task and model",
    color=muted,
    fontsize=10.4,
)
ax.set_xlim(0, 0.136)
ax.set_ylim(-0.055, 0.038)
ax.set_xticks([i / 100 for i in range(0, 13, 2)])
ax.set_yticks([i / 100 for i in range(-5, 4, 1)])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.2f}".replace("-", "−") if v else "0"))
ax.set_axisbelow(True)
ax.grid(True, color="#E4EBF1", linewidth=0.8)
ax.tick_params(length=0, pad=6)
ax.spines[:].set_visible(False)
ax.axhline(0, color="#8396A7", lw=1.3, zorder=1)
ax.set_xlabel("Mean cosine distance between query embeddings", labelpad=9, fontsize=11)
ax.set_ylabel("Change in nDCG@10", labelpad=9, fontsize=11)
for name, color, shape in specs.values():
    ax.plot([], [], color=color, marker=shape, markersize=7, linestyle="", label=name)
ax.legend(
    loc="upper right",
    ncols=2,
    frameon=False,
    bbox_to_anchor=(1.012, 1.139),
    handletextpad=0.1,
    columnspacing=1.15,
    fontsize=10.5,
)
ax.text(-0.064, 1.049, "Higher scores above zero", transform=ax.transAxes, fontsize=10, color=muted)
seen = set()
for row in read("conditions.csv"):
    if row["condition"] != "P1":
        continue
    m, t = row["model"], row["task"]
    assert (m, t) not in seen
    seen.add((m, t))
    _, color, shape = specs[m]
    vals = []
    for metric, column in [("shift_vs_empty", "shift_vs_P0"), ("gain_vs_empty", "delta_vs_P0")]:
        ref = interval[m, t, metric]
        v = float(row[column])
        assert abs(v - float(ref["mean"])) < 1e-7
        vals.append((v, [[v - float(ref["lo"])], [float(ref["hi"]) - v]]))
    (x, xe), (y, ye) = vals
    ax.errorbar(
        x,
        y,
        xerr=xe,
        yerr=ye,
        fmt=shape,
        color=color,
        ecolor=color,
        elinewidth=1,
        capsize=2.2,
        ms=7.6 if t == "coco" else 6.5,
        mec="white",
        mew=0.85,
        zorder=3,
    )
    dx, dy = positions[m][t]
    ax.annotate(
        row["dataset"],
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="center" if not dx else ("left" if dx > 0 else "right"),
        va="center",
        fontsize=10.1,
        color=color,
        fontweight="bold" if t == "coco" else "normal",
    )
assert len(seen) == 12
fig.text(
    0.043,
    0.083,
    "On MS COCO, the task instruction lowered Gemma’s nDCG@10 by 0.0362 and raised Qwen’s by 0.0103.",
    weight="bold",
    fontsize=10.5,
)
fig.text(
    0.043,
    0.036,
    "Whiskers show marginal 95% intervals from 10,000 paired cluster bootstrap draws. Each model has its own embedding space.",
    fontsize=9.5,
    color=muted,
)
fig.savefig(folder / "shift_gain.png", dpi=155)
fig.savefig(folder / "shift_gain.pdf")
