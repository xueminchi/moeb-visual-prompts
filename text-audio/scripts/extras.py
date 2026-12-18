"""Sensitivity checks for repeated text and matched audio-query diagnostics."""

import json
from pathlib import Path

import numpy as np
from analyze import ci, save, tasks

x = dict(np.load("evidence/gemma-au.npz"))
ad = dict(np.load("evidence/au_clusters.npz"))
rows = []
for name, mask in [("all", np.ones(len(ad["unique"]), bool)), ("unique_only", ad["unique"])]:
    cl = ad["cluster"][mask]
    y = {k: x["ndcg_" + k][mask] for k in ["P0", "P1", "D"]}
    rows.append(
        dict(
            rule=name,
            queries=len(cl),
            clusters=len(np.unique(cl)),
            **ci({"vs_default": y["P1"] - y["D"], "delta": y["P1"] - y["P0"]}, cl),
        )
    )
print("AudioCaps groups", rows)
save("audiocaps_sensitivity", rows)
rev = []
for k, n in [("au", 2), ("clo", 3), ("mac", 1)]:
    paths = [Path(f"evidence/rev-{k}-{j}.npz") for j in range(n)]
    if not all(f.exists() for f in paths):
        continue
    logs = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    assert len({row["gallery_hash"] for row in logs}) == 1
    assert all(row["repeat_max_error"] < 1e-5 for row in logs)
    log = logs[0]
    xs = [dict(np.load(p)) for p in paths]
    x = {a: np.concatenate([w[a] for w in xs]) for a in xs[0]}
    np.testing.assert_array_equal(x["index"], np.arange(log["n"]))
    vals = {c: x["ndcg_" + c] for c in ["D", "P0", "P1", "P2", "P3", "P4"]}
    h = {c: x["hit_" + c].astype(float) for c in vals}
    r = dict(
        task=tasks[k],
        clips=log["n"],
        captions=log["m"],
        merged=log["merged"],
        excluded=log["omitted"],
        clusters=len(set(x["cluster"])),
        **{t: v.mean() for t, v in vals.items()},
        **{"hit5_" + t: v.mean() for t, v in h.items()},
        **ci(
            {
                "shift": x["dist"],
                "delta": vals["P1"] - vals["P0"],
                "vs_default": vals["P1"] - vals["D"],
                "changed": x["lost"] > 0,
                "jaccard": (10 - x["lost"]) / (10 + x["lost"]),
            },
            x["cluster"],
        ),
    )
    print(
        k,
        {
            t: round(float(r[t]), 5)
            for t in [
                "D",
                "P0",
                "P1",
                "P2",
                "P3",
                "P4",
                "delta",
                "delta_lo",
                "delta_hi",
                "vs_default",
                "vs_default_lo",
                "vs_default_hi",
                "changed",
            ]
        },
    )
    rev.append(r)
save("audio_query", rev)
