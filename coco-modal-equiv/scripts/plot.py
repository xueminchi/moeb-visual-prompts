"""Two comparisons with the same six fixed galleries. Values in nDCG@10 points."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
root = Path(sys.argv[1])
dest = root / "figures"
dest.mkdir(exist_ok=True, parents=True)


def read(name):
    return list(csv.DictReader((root / "results" / f"{name}.csv").open()))


scores = read("summary")
comps = read("comparisons")
cs = {(r["task"], r["contrast"]): r for r in comps}
keys = [s["task"] for s in scores]
names = [
    "Image → text",
    "Image → human speech",
    "Image → TTS speech",
    "Text → image",
    "Human speech → image",
    "TTS speech → image",
]
ink = "#142B3E"
muted = "#475F71"
line = "#D8E1E6"
blue = "#096A80"
gold = "#A65019"
grey = "#879BA4"
fig = plt.figure(figsize=(12.5, 7.45), facecolor="white")
a = fig.add_axes([0, 0, 1, 1])
a.set_xlim(0, 1250)
a.set_ylim(745, 0)
a.axis("off")


def t(x, y, txt, sz=10, c=ink, w="normal", ha="left", **kw):
    a.text(x, y, txt, fontsize=sz, color=c, fontweight=w, ha=ha, va="center", **kw)


def h(x, z, y, c=line, lw=0.7):
    a.plot([x, z], [y, y], color=c, lw=lw, zorder=0)


def f(v, d=2):
    return f"{v:+.{d}f}".replace("-", "−") if abs(v) > 0.0001 else "0.00"


t(37, 30, "MOEB    /    5363         INDEPENDENT EXPERIMENT", 9.4, blue, "bold")
t(1210, 30, "EMBEDDINGGEMMA 2     •     COCO MODALITY EQUIVALENCE", 9, muted, "bold", "right")
t(37, 74, "Image-to-speech gains persist without “spoken” in this sample", 21, ink, "bold")
t(
    38,
    114,
    "120 matched items per direction   /   Fixed galleries   /   Change in nDCG@10 points on a 0–100 scale",
    11,
    muted,
)
h(37, 1211, 141)
t(39, 174, "Retrieval direction", 12, ink, "bold")
t(336, 174, "A    Task sentences vs. default", 12.5, blue, "bold")
t(774, 174, "B    Effect of adding “spoken”", 12.5, gold, "bold")
t(39, 202, "Query → target", 9.5, muted)
t(336, 202, "Four phrasings, one point each", 9.5, muted)
t(774, 202, "First template, paired 95% bootstrap interval", 9.5, muted)
t(305, 239, "Default", 9, muted, "bold", "right")
t(740, 239, "Range", 9, muted, "bold", "right")
t(1209, 239, "Effect  [95% CI]", 9, muted, "bold", "right")
grid = [(349, 609, -2.2, 3.2, [-2, -1, 0, 1, 2, 3]), (784, 1020, -2.6, 2.6, [-2, -1, 0, 1, 2])]


def xp(j, v):
    left, right, mi, ma, _ = grid[j]
    return left + (right - left) * (v - mi) / (ma - mi)


for j, (_, _, _, _, steps) in enumerate(grid):
    for tick in steps:
        xx = xp(j, tick)
        t(
            xx,
            239,
            "0" if tick == 0 else f(tick, 0),
            9,
            muted if tick else ink,
            "bold" if tick == 0 else "normal",
            "center",
        )
        a.plot(
            [xx, xx], [257, 566], lw=1 if tick == 0 else 0.65, c=ink if tick == 0 else line, zorder=0.2
        )
for i, (k, row) in enumerate(zip(keys, scores, strict=True)):
    y = 282 + i * 50 + 11 * (i >= 3)
    if i == 3:
        h(38, 1210, y - 31)
    t(38, y, names[i], 10, ink, "bold" if i in (1, 2) else "normal")
    t(305, y, format(float(row["base"]), ".2f"), 10, muted, "normal", "right")
    shifts = [float(cs[k, row["family"] + str(b) + "-D"]["delta_pp"]) for b in [1, 2, 3, 4]]
    x = [xp(0, s) for s in shifts]
    a.plot([min(x), max(x)], [y, y], lw=2, c=blue)
    a.scatter(x, [y] * 4, s=37, facecolor=blue, edgecolor="white", lw=0.75, zorder=4)
    t(742, y, f(min(shifts)) + " to " + f(max(shifts)), 9.6, blue, "bold", "right")
    v = cs[k, "S1-G1"]
    z, lo, hi = [float(v[k]) for k in ("delta_pp", "ci_lo", "ci_hi")]
    assert lo >= grid[1][2] and hi <= grid[1][3], (lo, hi)
    a.plot([xp(1, lo), xp(1, hi)], [y, y], lw=1.75, c=gold, marker="|", ms=7)
    a.scatter([xp(1, z)], [y], s=41, color=gold, edgecolor="white", lw=0.65, zorder=4)
    t(1209, y, f(z) + "  [" + f(lo) + ", " + f(hi) + "]", 9.6, gold, "bold", "right")
h(38, 1210, 589)
t(39, 616, "Controlled comparison for image queries", 10.5, ink, "bold")
t(
    39,
    642,
    "“Find the caption that describes this image.”     →     “Find the spoken caption that describes this image.”",
    11,
    ink,
)
t(
    39,
    679,
    "A uses the task sentence and three rewrites, with “spoken” on speech tasks. B holds wording fixed except for one word.",
    9.7,
    muted,
)
t(
    39,
    702,
    "For caption queries, B adds “spoken” to the source description. Intervals are pointwise and conditional on the candidate pool.",
    9.7,
    muted,
)
t(
    39,
    724,
    "None of the five primary tests passed Holm correction. TTS means synthesized speech. All six directions share content.",
    9.7,
    muted,
)
for ext in ["pdf", "png"]:
    fig.savefig(dest / ("coco_spoken." + ext), dpi=150)
