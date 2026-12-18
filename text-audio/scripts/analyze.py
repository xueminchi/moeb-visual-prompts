"""Analyze paired observables without loading models, media or raw query texts."""

import csv
import json
from pathlib import Path

import numpy as np

tasks = {
    "sci": "SciFact",
    "nf": "NFCorpus",
    "arg": "ArguAna",
    "flickr": "Flickr30k",
    "coco": "MS COCO",
    "mars": "Mars-VL-Pairs",
    "au": "AudioCaps",
    "clo": "Clotho v2",
    "mac": "MACS v2",
    "vatex": "VATEX v2",
    "msrvtt": "MSR-VTT",
    "msvd": "MSVD",
}
mods = dict(zip(tasks, [m for m in ["Text", "Image", "Audio", "Video"] for _ in range(3)], strict=True))
repo = Path(__file__).resolve().parents[2]
with (repo / "reference/main.csv").open(newline="") as f:
    visual = {x["task"]: x for x in csv.DictReader(f) if x["model"] == "gemma"}


def ci(xs, cl, draws=10000):
    # Matched resampling of entire relevance components. Gallery and prompts are fixed.
    r = np.random.default_rng(5363)
    x = np.column_stack(list(xs.values())).astype("float64")
    lab, ix = np.unique(cl, return_inverse=True)
    ix = ix.ravel()
    size = np.bincount(ix)
    m = len(size)
    sums = np.zeros((m, x.shape[1]))
    np.add.at(sums, ix, x)
    sims = np.empty((draws, x.shape[1]))
    for start in range(0, draws, 128):
        n = min(128, draws - start)
        draw = r.integers(0, m, size=(n, m))
        hist = np.bincount((draw + m * np.arange(n)[:, None]).ravel(), minlength=m * n).reshape(n, m)
        sims[start : start + n] = hist @ sums / (hist @ size)[:, None]
    lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
    out = {}
    for k, a, b, v in zip(xs, lo, hi, x.mean(0), strict=True):
        out[k] = v
        out[k + "_lo"] = a
        out[k + "_hi"] = b
    return out


def read(m, k):
    v = k in visual
    p = (repo / "evidence" if v else Path("evidence")) / f"{m}-{k}.npz"
    if not p.exists():
        return
    if v:
        d = visual[k]
        n, g = int(d["n"]), int(d["gallery"])
    else:
        d = json.loads(p.with_suffix(".json").read_text())
        assert d["repeated"] == ("P1" if m in ("gemma", "clap") else "D")
        n, g = d["n"], d["m"]
    x = dict(np.load(p, allow_pickle=False))
    assert all(len(a) == n and np.isfinite(a).all() for a in x.values())

    def get(cond, kind="ndcg", ref="P1"):
        if v:
            key = (
                cond
                + "_"
                + {"ndcg": "score", "dist": "vs_" + ref, "lost": "loss", "top1": "top1"}[kind]
            )
        else:
            key = kind + "_" + cond + ("_" + ref if kind in ("dist", "lost", "top1") else "")
        return x[key].astype(float)

    r = dict(
        task=tasks[k], gallery=mods[k], model=m, n=n, documents=g, clusters=len(np.unique(x["cluster"]))
    )
    return v, d, x, get, r


def save(name, rows):
    if not rows:
        return
    with open("results/" + name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, lineterminator="\n", fieldnames=list(dict.fromkeys(z for row in rows for z in row))
        )
        w.writeheader()
        w.writerows(rows)


def run():
    main = []
    controls = []
    audio = []
    sens = []
    arms = []
    word = []
    for k in tasks:
        ret = read("gemma", k)
        if ret is None:
            continue
        v, d, x, get, r = ret
        scores = {c: get(c) for c in ["D", "P0", "P1", "P2", "P3", "P4"]}
        means = {c: a.mean() for c, a in scores.items()}
        if v:
            for t, z in zip(["default", "empty", "task_score"], ["D", "P0", "P1"], strict=True):
                assert abs(float(d[t]) - means[z]) < 1e-7
        else:
            assert all(abs(d["arms"][t]["ndcg"] - a) < 1e-7 for t, a in means.items())
        diffs = np.array([means["P" + str(i)] for i in range(1, 5)])
        shift = get("P1", "dist", "P0")
        loss = get("P2", "lost")
        tied = x["tie"] if v else x["ties_P1"] | x["ties_P2"]
        delta = scores["P1"] - scores["P0"]
        native = scores["P1"] - scores["D"]
        chg = loss > 0
        obs = {
            "delta": delta,
            "vs_default": native,
            "default_vs_empty": scores["D"] - scores["P0"],
            "shift": shift,
            "changed": chg,
            "p2_delta": scores["P2"] - scores["P1"],
            "jaccard": (10 - loss) / (10 + loss),
        }
        result = {
            **r,
            **means,
            "range": np.ptp(diffs),
            "default_beats_all": int(means["D"] > max(diffs)),
            "ties": sum(tied),
            "changed_untied": chg[~tied].mean(),
            "top1_changed": get("P2", "top1").mean(),
            "mean_lost": loss.mean(),
            **ci(obs, x["cluster"]),
        }
        if v:
            for t, z in zip(
                ["P1_shift", "P1_gain", "P2_change"], ["shift", "delta", "changed"], strict=True
            ):
                assert abs(float(d[t]) - result[z]) < 1e-7
        main.append(result)
        for t, a in scores.items():
            arms.append(
                {
                    **r,
                    "arm": t,
                    "ndcg": a.mean(),
                    "delta_vs_empty": (a - scores["P0"]).mean(),
                    "hit5": get(t, "hit").mean() if mods[k] == "Audio" else "",
                }
            )
        for t in ("P2", "P3", "P4"):
            ls = get(t, "lost")
            word.append(
                {
                    **r,
                    "arm": t,
                    "ndcg_diff_vs_P1": means[t] - means["P1"],
                    "jaccard": ((10 - ls) / (10 + ls)).mean(),
                    "top10_changed": (ls > 0).mean(),
                    "top1_changed": get(t, "top1").mean(),
                }
            )
        if k == "arg":
            mask = x["reachable"]
            assert not mask.all() and all(np.all(a[~mask] == 0) for a in scores.values())
            sens.append(
                dict(
                    task=tasks[k],
                    n_scored=sum(mask),
                    excluded=sum(~mask),
                    **{t: a[mask].mean() for t, a in scores.items()},
                    **ci({z: a[mask] for z, a in obs.items()}, x["cluster"][mask]),
                )
            )
        if mods[k] == "Audio":
            hv = {t: get(t, "hit") for t in means}
            audio.append(
                {
                    **r,
                    **{t: a.mean() for t, a in hv.items()},
                    **ci(
                        {"delta": hv["P1"] - hv["P0"], "vs_default": hv["P1"] - hv["D"]}, x["cluster"]
                    ),
                }
            )
        print(
            k,
            *[
                round(result[z] * 100, 3)
                for z in [
                    "P0",
                    "P1",
                    "D",
                    "delta",
                    "delta_lo",
                    "delta_hi",
                    "vs_default",
                    "vs_default_lo",
                    "vs_default_hi",
                    "shift",
                    "changed",
                    "range",
                ]
            ],
            flush=True,
        )
    for k in tasks:
        for model in ["nano", "small", "clap", "clip", "gemma"]:
            row = read(model, k)
            if not row:
                continue
            v, d, x, get, r = row
            if model in ("nano", "small"):
                cond = ["no_prefix", "matching", "both"]
                ref = "D"
            elif model in ("clip", "clap"):
                cond = ["P1", "P2", "P3", "P4", "prefix"]
                ref = "D"
            elif "ndcg_prefix" in x or "prefix_score" in x:
                cond = ["prefix"]
                ref = "P0"
            else:
                continue
            for t in cond:
                a = get(t)
                b = get(ref)
                if model in ("clip", "clap") and t != "prefix":
                    assert np.array_equal(a, b)
                shift = x["prefix_shift"] if t == "prefix" and v else get(t, "dist", ref)
                loss = get(t, "lost", ref)
                rank_available = not (v and model == "gemma" and t == "prefix")
                mask = (
                    ~x["truncated"]
                    if v and "truncated" in x
                    else x["prefix_len"] <= 77
                    if "prefix_len" in x
                    else np.ones(len(a), bool)
                )
                controls.append(
                    {
                        **r,
                        "condition": t,
                        "ref": ref,
                        "ndcg_ref": b.mean(),
                        "ndcg": a.mean(),
                        "delta": (a - b).mean(),
                        "shift": shift.mean(),
                        "changed": (loss > 0).mean() if rank_available else "",
                        "jaccard": ((10 - loss) / (10 + loss)).mean() if rank_available else "",
                        "untruncated_n": mask.sum() if t == "prefix" else "",
                        "delta_untruncated": (a - b)[mask].mean() if t == "prefix" else "",
                        "hit5": get(t, "hit").mean() if mods[k] == "Audio" else "",
                    }
                )
    save("main", main)
    save("models", controls)
    save("wording", word)
    save("audio_hit5", audio)
    save("conditions", arms)
    save("arguana_sensitivity", sens)
    print(
        "queries", sum(x["n"] for x in main), "default_all", sum(x["default_beats_all"] for x in main)
    )


if __name__ == "__main__":
    run()
