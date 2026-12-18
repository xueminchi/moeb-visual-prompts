"""Emit drop-in LaTeX tabulars with units specified by the accompanying captions."""

import csv
from pathlib import Path

root = Path("paper")


def read(s):
    return list(csv.DictReader(open("results/" + s + ".csv")))


def f(r, k, plus=False):
    return f"{100 * float(r[k]):+.2f}" if plus else f"{100 * float(r[k]):.2f}"


def interval(r, k):
    return "$" + f(r, k, True) + r"\;[" + f(r, k + "_lo") + ", " + f(r, k + "_hi") + "]$"


def tab(name, cols, head, lines):
    t = [r"\begin{tabular}{@{}" + cols + r"@{}}", r"\toprule", head + r" \\", r"\midrule"]
    for row in lines:
        if row is None:
            t.append(r"\addlinespace[3.5pt]")
        else:
            t.append(" & ".join(map(str, row)) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (root / (name + ".tex")).write_text("\n".join(t) + "\n")


main = read("main")
rows = []
for i, r in enumerate(main):
    if i and i % 3 == 0:
        rows.append(None)
    rows.append(
        [
            r["gallery"] if i % 3 == 0 else "",
            r["task"],
            f"{int(r['documents']):,}",
            *(f(r, k) for k in ["P0", "D", "P1", "range"]),
            f"{float(r['shift']):.4f}",
            f"{float(r['jaccard']):.3f}",
        ]
    )
tab(
    "scores",
    "llrrrrrrr",
    r"Target & Task & Docs & Empty & Default & Sentence & Range & Shift & $J_{10}$",
    rows,
)
tab(
    "hits",
    "lrrrrr",
    [r"Task & Empty & Default & Sentence & Sentence $-$ empty & Sentence $-$ default"][0],
    [
        [
            r["task"],
            *(f(r, k) for k in ["P0", "D", "P1"]),
            interval(r, "delta"),
            interval(r, "vs_default"),
        ]
        for r in read("audio_hit5")
    ],
)
mods = read("models")


def take(task, m, t):
    return next(x for x in mods if x["task"] == task and x["model"] == m and x["condition"] == t)


lines = []
for r in main:
    if r["gallery"] not in ("Image", "Audio"):
        continue
    m = "clip" if r["gallery"] == "Image" else "clap"
    z = take(r["task"], m, "P1")
    p = take(r["task"], m, "prefix")
    assert float(z["shift"]) == float(z["changed"]) == 0
    lines.append(
        [
            m.upper(),
            r["task"],
            f(p, "ndcg_ref"),
            f(z, "delta"),
            f(p, "ndcg"),
            "$" + f(p, "delta", True) + "$",
            f"{float(p['shift']):.4f}",
            f"{float(p['changed']) * 100:.1f}" + r"\%",
        ]
    )
tab(
    "pipeline",
    "llrrrrrr",
    r"Model & Task & Native & $\Delta$Meta & Prefix & $\Delta$Prefix & Shift & Changed",
    lines,
)
if len([r for r in mods if r["model"] == "small"]) == 36:
    rows = []
    for i, r in enumerate(main):
        if i and i % 3 == 0:
            rows.append(None)
        line = [r["task"]]
        for m in ["nano", "small"]:
            z = [take(r["task"], m, t) for t in ["no_prefix", "matching", "both"]]
            line += [f(z[0], "ndcg_ref")] + ["$" + f(a, "delta", True) + "$" for a in z]
        rows.append(line)
    tab(
        "adapter",
        "lrrrrrrrr",
        r"& \multicolumn{4}{c}{Jina Omni Nano} & \multicolumn{4}{c}{Jina Omni Small} \\ \cmidrule(lr){2-5}\cmidrule(l){6-9} Task & Native & No prefix & Adapter & Both & Native & No prefix & Adapter & Both",
        rows,
    )
if Path("results/audio_query.csv").exists():
    rows = []
    for q in read("audio_query"):
        rows.append(
            [
                q["task"],
                f"{int(q['clips']):,}",
                f"{int(q['captions']):,}",
                *(f(q, k) for k in ["P0", "D", "P1"]),
                interval(q, "vs_default"),
                f"{100 * float(q['changed']):.1f}" + r"\%",
            ]
        )
    tab(
        "reverse",
        "lrrrrrrr",
        r"Task & Clips & Captions & Empty & Default & Sentence & Sentence $-$ default & Changed",
        rows,
    )
