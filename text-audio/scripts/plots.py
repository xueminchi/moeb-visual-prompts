"""Rebuild manuscript figures from the verified summary."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
    }
)
ink = "#142F43"
muted = "#486276"
line = "#DCE4E8"
blue = "#056D82"
red = "#C44A19"
mpl.rcParams.update(
    {"text.color": ink, "xtick.color": muted, "ytick.color": muted, "axes.labelcolor": ink}
)
data = [
    {k: v if k in ("task", "model", "gallery") else float(v) for k, v in row.items()}
    for row in csv.DictReader(open("results/main.csv"))
]
assert len(data) == 12
out = Path("paper")


def save(f, key):
    for ext in ["pdf", "svg", "png"]:
        f.savefig(
            out / (key + "." + ext), dpi=340, facecolor="white", bbox_inches="tight", pad_inches=0.04
        )
    plt.close(f)


def nice(x):
    return f"{x:+.2f}".replace("-", "−")


y = np.array([i + 0.38 * (i // 3) for i in range(12)])


def base(ax):
    ax.set_ylim(y[-1] + 0.64, -0.63)
    ax.set_yticks([])
    ax.tick_params(length=0, pad=3, labelsize=7.3)
    for j in [0, 2]:
        ax.axhspan(y[j * 3] - 0.58, y[j * 3 + 2] + 0.58, facecolor="#F2F6F8", lw=0, zorder=-2)


def label(ax, x, s, ha="left"):
    ax.text(x, 1.027, s, ha=ha, transform=ax.transAxes, va="bottom", fontsize=8.0, weight="bold")


f = plt.figure(figsize=(7.3, 4.45))
a = f.add_axes([0.008, 0.097, 0.322, 0.822])
b = f.add_axes([0.33, 0.097, 0.414, 0.822])
c = f.add_axes([0.744, 0.097, 0.256, 0.822])
for ax in [a, b, c]:
    base(ax)
for ax in [a, c]:
    ax.set_xlim(0, 1)
    ax.set_xticks([])
label(a, 0.018, "Target")
label(a, 0.238, "Task")
label(a, 0.961, "Queries", "right")
label(b, 0.5, "Gain over empty slot", "center")
label(c, 0.5, "Sentence − default", "center")
b.set_xlim(-10, 10)
b.set_xticks([-8, -4, 0, 4, 8])
for x in b.get_xticks():
    b.axvline(x, color=("#8296A0" if x == 0 else line), lw=(0.9 if x == 0 else 0.52), zorder=-1)
b.set_xlabel("nDCG@10 difference (points)", labelpad=3)
for i, (row, z) in enumerate(zip(data, y, strict=True)):
    if i % 3 == 1:
        a.text(0.018, z, row["gallery"], color=muted, va="center", fontsize=7.6)
    a.text(0.238, z, row["task"], va="center", fontsize=7.8)
    a.text(0.961, z, f"{int(row['n']):,}", ha="right", va="center", fontsize=7.4, color=muted)
    for k, dy, col, mark in [("default_vs_empty", -0.164, blue, "o"), ("delta", 0.164, red, "D")]:
        val = row[k] * 100
        lo = row[k + "_lo"] * 100
        hi = row[k + "_hi"] * 100
        b.errorbar(
            val,
            z + dy,
            xerr=[[val - lo], [hi - val]],
            fmt=mark,
            color=col,
            ms=4 if mark == "o" else 3.55,
            mec="white",
            mew=0.45,
            lw=1.05,
            zorder=3,
        )
    v, lo, hi = [100 * row[x] for x in ["vs_default", "vs_default_lo", "vs_default_hi"]]
    c.text(
        0.278,
        z,
        nice(v),
        ha="right",
        va="center",
        fontsize=7.65,
        fontweight="bold" if hi < 0 else "normal",
    )
    c.text(
        0.996,
        z,
        f"[{lo:.2f}, {hi:.2f}]".replace("-", "−"),
        ha="right",
        va="center",
        fontsize=7.25,
        color=muted,
    )
handles = [
    Line2D([0], [0], color=co, marker=m, lw=1.1, ms=4.4, label=t)
    for t, co, m in [("Native default", blue, "o"), ("Task sentence", red, "D")]
]
b.legend(
    handles=handles,
    bbox_to_anchor=(0.5, 1.078),
    loc="lower center",
    frameon=False,
    ncol=2,
    fontsize=8.1,
    handlelength=1.65,
    columnspacing=1.8,
    borderaxespad=0,
)
save(f, "instruction_effects")
colors = {"Text": "#8F4883", "Image": "#226295", "Audio": "#B94F19", "Video": "#007864"}
marks = dict(zip(colors, "s^oD", strict=True))
f = plt.figure(figsize=(7.3, 3.77))
a = f.add_axes([0.069, 0.15, 0.388, 0.705])
b = f.add_axes([0.705, 0.15, 0.282, 0.705])
f.text(0.004, 0.966, "A   Displacement and gain", weight="bold", fontsize=9.5)
f.text(0.53, 0.966, "B   Rank changes after one verb swap", weight="bold", fontsize=9.5)
a.set_xlim(0.003, 0.116)
a.set_ylim(-8.55, 2.0)
a.set_yticks([-8, -6, -4, -2, 0, 2])
a.set_xticks([0.02, 0.04, 0.06, 0.08, 0.1])
a.grid(color=line, lw=0.5)
a.axhline(0, color="#778D9A", lw=0.85)
a.set_xlabel("Mean cosine distance")
a.set_ylabel("Sentence − empty slot (nDCG@10 points)")
a.tick_params(length=0, pad=3, labelsize=7.35)
offsets = {
    "ArguAna": (-5, 0, "right"),
    "SciFact": (6, 2, "left"),
    "NFCorpus": (-5, -1, "right"),
    "Flickr30k": (-3, 7, "left"),
    "MS COCO": (6, 4, "left"),
    "Mars-VL-Pairs": (6, -5, "left"),
    "AudioCaps": (-2, 19, "center"),
    "Clotho v2": (-14, -6, "right"),
    "MACS v2": (6, -8, "left"),
    "VATEX v2": (-15, -5, "right"),
    "MSR-VTT": (-20, -5, "right"),
    "MSVD": (-11, -9, "right"),
}
base(b)
b.set_xlim(0, 100)
b.set_xticks([0, 25, 50, 75, 100])
b.grid(axis="x", color=line, lw=0.52)
b.set_xlabel("Queries affected (%)", labelpad=4)
for r, z in zip(data, y, strict=True):
    x = r["shift"]
    v = r["delta"] * 100
    name = r["task"]
    cat = r["gallery"]
    col = colors[cat]
    a.scatter(x, v, color=col, s=23, marker=marks[cat], edgecolor="white", linewidth=0.5, zorder=4)
    dx, dy, ha = offsets[name]
    a.annotate(
        name,
        (x, v),
        xytext=(dx, dy),
        ha=ha,
        va="center",
        textcoords="offset points",
        color=ink,
        fontsize=7.1,
        arrowprops=dict(arrowstyle="-", lw=0.48, color=muted, shrinkA=1.35, shrinkB=2.8)
        if abs(dx) > 9 or abs(dy) > 8
        else None,
    )
    b.text(-4, z, name, ha="right", va="center", fontsize=7.5)
    top1, top10 = 100 * r["top1_changed"], 100 * r["changed"]
    b.plot([top1, top10], [z, z], color="#95A8B4", lw=1.35, zorder=2)
    b.scatter([top1], [z], s=18, facecolor="white", edgecolor=ink, lw=1.05, zorder=3)
    b.scatter([top10], [z], s=19, c=ink, zorder=3)
a.legend(
    handles=[
        Line2D([0], [0], color=c, marker=marks[g], lw=0, ms=4, label=g) for g, c in colors.items()
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 1.027),
    fontsize=7.1,
    frameon=False,
    ncol=4,
    handletextpad=0.25,
    columnspacing=0.72,
    handlelength=1,
    borderaxespad=0,
)
b.legend(
    handles=[
        Line2D([0], [0], color=ink, mfc=m, marker="o", lw=0, ms=4, label=t)
        for m, t in [("white", "Top result"), (ink, "Top-10 set")]
    ],
    loc="lower center",
    bbox_to_anchor=(0.34, 1.027),
    frameon=False,
    fontsize=7.2,
    ncol=2,
    columnspacing=1,
    handletextpad=0.2,
    borderaxespad=0,
)
save(f, "shift_and_ranking")
