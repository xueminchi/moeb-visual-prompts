"""Plot the query-prefix experiment from aggregate rows. Requires Matplotlib."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

folder = out = Path(sys.argv[1])

with (folder / "prefix_answers.csv").open() as f:
    data = {
        (row["task"], row["model"]): row for row in csv.DictReader(f) if row["sample"] == "untruncated"
    }
assert len(data) == 9
labels = [
    ("clip", "CLIP ViT-B/32", "#AD561D", "s"),
    ("gemma", "EmbeddingGemma 2", "#00776D", "o"),
    ("qwen", "Qwen3-VL-Embedding-2B", "#6846A8", "D"),
]
ink = "#192E45"
muted = "#465F79"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "font.size": 10,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "pdf.fonttype": 42,
    }
)
fig = plt.figure(figsize=(11.4, 6.15))
fig.text(0.035, 0.917, "What if every model reads the same instruction?", weight="bold", fontsize=18)
fig.text(
    0.035,
    0.858,
    "The same sentence precedes each caption. The comparison uses the original caption alone and a fixed image gallery.",
    color=muted,
    fontsize=10.5,
)
for i, (_m, name, c, mark) in enumerate(labels):
    x = [0.044, 0.268, 0.54][i]
    fig.add_artist(plt.Line2D([x], [0.79], transform=fig.transFigure, marker=mark, ms=7, color=c))
    fig.text(x + 0.017, 0.789, name, va="center", fontsize=10.3)
for j, (key, title) in enumerate([("shift", "Mean cosine distance"), ("gain", "Change in nDCG@10")]):
    ax = fig.add_axes([0.2 + j * 0.411, 0.225, 0.34, 0.452])
    ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=12)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_ylim(0, 9)
    ax.grid(axis="x", color="#DEe6ef", linewidth=0.7)
    ax.axvline(0, color="#8DA1B6", lw=1)
    for a in (3, 6):
        ax.axhline(a, c="#D8E1EA", lw=0.7)
    if j == 0:
        high = max(float(v["shift_hi"]) for v in data.values())
        ax.set_xlim(0, high * 1.33)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5))
    else:
        ax.set_xlim(min(float(v["gain_lo"]) for v in data.values()) - 0.009, 0.043)
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:+.2f}".replace("-", "−") if v else "0")
        )
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.03))
    for tid, task in enumerate(["flickr", "coco", "mars"]):
        y = 7.5 - 3 * tid
        if j == 0:
            r = data[task, "clip"]
            ax.text(
                -0.486,
                y + 0.17,
                r["dataset"],
                transform=ax.get_yaxis_transform(),
                weight="bold",
                va="center",
                fontsize=11,
            )
            ax.text(
                -0.486,
                y - 0.46,
                f"{int(r['n']):,} queries",
                transform=ax.get_yaxis_transform(),
                color=muted,
                va="center",
                fontsize=10,
            )
        for i, (m, _, c, mark) in enumerate(labels):
            row = data[task, m]
            p, lo, hi = (float(row[key + s]) for s in ("", "_lo", "_hi"))
            ypos = y + 0.84 * (1 - i)
            ax.errorbar(
                p, ypos, xerr=[[p - lo], [hi - p]], fmt=mark, color=c, ms=6, elinewidth=1.3, capsize=2
            )
            txt = (f"{p:+.4f}" if j else f"{p:.4f}").replace("-", "−")
            ax.annotate(
                txt,
                (hi, ypos),
                xytext=(6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=c,
                fontsize=9.2,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                weight="bold",
            )
fig.text(
    0.035,
    0.105,
    "All three models use the same 32,041 queries after excluding 15 captions at risk of truncation. Error bars show paired 95% intervals.",
    fontsize=9.7,
    color=muted,
)
fig.text(
    0.035,
    0.055,
    "The instruction goes in the query text. Dedicated instruction slots stay empty. Distances refer to each model’s own embedding space.",
    fontsize=9.7,
    color=muted,
)
fig.savefig(folder / "prefix_comparison.png", dpi=148)
fig.savefig(folder / "prefix_comparison.pdf")
