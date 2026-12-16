"""Reduce a run to scalar diagnostics. No captions, vectors or document identifiers."""

import numpy as np

from .config import TEXT, arms
from .retrieval import require, stats


def distance(x, y):
    return 1 - np.clip(np.einsum("ij,ij->i", x, y, dtype=np.float64), -1, 1)


def summarize_ranks(model, clusters, gold, tops, shifts, gaps, clipped=None):
    """All ranks refer to the same gallery and query order within a cell."""
    ref = "P1" if model in TEXT or model == "clip" else "D"
    before = tops[ref][:, :10]
    n = len(before)
    require(n == len(gold) == len(clusters) and np.all((gold >= 0).any(1)), "Invalid labels")
    out = {"cluster": np.asarray(clusters, dtype=np.int32)}
    for k, v in tops.items():
        require(
            len(v) == n
            and v.shape[1] >= 10
            and (v >= 0).all()
            and np.all(np.diff(np.sort(v[:, :10], axis=1), axis=1) > 0),
            "Invalid top ten",
        )
        s = stats(before, v, gold)
        out[k + "_score"] = s["sb"]
        out[k + "_loss"] = s["loss"].astype(np.uint8)
        out[k + "_top1"] = s["top1"]
        if model in TEXT and k == "P2":
            for flag in ["top5_exit", "only_tenth", "fixed", "miss"]:
                out[flag] = s[flag]
            for cut in [3, 5]:
                shared = (before[:, :cut, None] == v[:, None, :cut]).any(2).sum(1)
                out[f"loss{cut}"] = (cut - shared).astype(np.uint8)
    if model in TEXT:
        out.update(gap=gaps["P1"], tie=(gaps["P1"] == 0) | (gaps["P2"] == 0))
    for k, v in shifts.items():
        require(len(v) == n and np.isfinite(v).all(), "Invalid distance")
        out[k] = v
    if clipped is not None:
        out["truncated"] = clipped
    return out


def reduce_vectors(model, clusters, gold, docs, gallery, vectors, clipped, verify=True):
    from .retrieval import score

    ranks = {k: score(x, gallery, docs, gold, verify=verify) for k, x in vectors.items()}
    baseline = "P0" if model in TEXT else "D"
    ref = "P1" if model in TEXT or model == "clip" else "D"
    for k in ["repeat", *arms(model)] if model == "clip" else ["repeat"]:
        np.testing.assert_array_equal(ranks[ref].top[:, :10], ranks[k].top[:, :10])
    if model == "qwen":
        np.testing.assert_array_equal(ranks["P1"].top[:, :10], ranks["D"].top[:, :10])
    ranks.pop("repeat")
    shifts = {}
    for k in arms(model):
        for target in ["P0", "D", "P1"] if model in TEXT else ["D"]:
            shifts[k + "_vs_" + target] = (
                np.zeros(len(gold))
                if k == target or model == "clip"
                else distance(vectors[k], vectors[target])
            )
    if "period" in ranks:
        shifts["period_shift"] = distance(vectors["P1"], vectors["period"])
    if "prefix" in ranks:
        shifts["prefix_shift"] = distance(vectors[baseline], vectors["prefix"])
    width = max(map(len, gold))
    padded = np.array([row + [-1] * (width - len(row)) for row in gold], dtype=np.int32)
    out = summarize_ranks(
        model,
        clusters,
        padded,
        {k: v.top for k, v in ranks.items()},
        shifts,
        {k: v.gap for k, v in ranks.items()},
        clipped,
    )
    for k, r in ranks.items():
        np.testing.assert_allclose(out[k + "_score"], r.ndcg, rtol=0, atol=1e-10)
    return out
