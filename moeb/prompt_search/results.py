"""Freeze choices before held-out evaluation. Rebuild results from per-query observations."""

import csv
import json

import numpy as np

from moeb.retrieval import digest, require

from . import DEFAULT, FIXED, MODES, RELEASE, SEEDS
from .data import indices
from .search import valid_label


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def challenger(scores):
    return max((p for p in scores if p != DEFAULT), key=scores.get)


def choices(folder, mode):
    """Reconstruct the original lock with both GEPA and external dev selections."""
    inputs = ["train-fixed.json", "dev-fixed.json"]
    train, dev = [read(folder / f)["scores"] for f in inputs]
    require(list(train) == list(dev) == list(FIXED[mode]), "Fixed pool changed")
    winner = max(dev, key=dev.get)
    require(winner == read(folder / inputs[1])["winner"], "Wrong fixed selection")
    arms = {"default": DEFAULT, "simple": winner}
    pools = {"fixed": (train, dev)}
    for seed in SEEDS:
        inputs.append(f"dev-gepa-{seed}.json")
        run = read(folder / inputs[-1])
        pool = run["pool"]
        require(
            run["seed"] == seed and pool[0] == DEFAULT and len(set(pool)) == len(pool) == 12,
            "Invalid pool",
        )
        require(all(valid_label(p, mode) for p in pool), "Invalid prompt")
        require([m["child"] for m in run["mutations"]] == pool[1:], "Missing proposal")
        accepted = [c["instruction"] for c in run["accepted"]]
        inner = dict(zip(accepted, run["inner_scores"], strict=True))
        require(
            set(inner) <= set(pool) and inner[run["raw"]] == max(inner.values()), "Wrong inner winner"
        )
        tr, dv = run["train_means"], run["dev_means"]
        require(pool == list(tr) == list(dv), "Incomplete scoring")
        require(
            abs(tr[DEFAULT] - train[DEFAULT]) < 1e-6 and abs(dv[DEFAULT] - dev[DEFAULT]) < 1e-6,
            "Baseline changed",
        )
        require(run["chosen"] == max(dv, key=dv.get), "Wrong dev selection")
        pools[f"gepa{seed}"] = (tr, dv)
        arms[f"gepa{seed}"] = run["chosen"]
        arms[f"internal{seed}"] = run["raw"]
        if mode == "short":
            arms[f"alternative{seed}"] = challenger(dv)
    if mode == "short":
        arms["alternative_fixed"] = challenger(dev)
    else:
        arms.update(empty="", sentence=FIXED[mode][9])
    spec = dict(
        arms=arms,
        inputs={f: digest((folder / f).read_bytes()) for f in inputs},
        split=digest((folder / "ready.json").read_bytes()),
        n=5120,
    )
    return spec, pools


def summarize(arms, scores, changed):
    """Paired image-level percentile intervals, resampling the same images across arms."""
    names = list(arms)
    require(set(arms) == set(scores) == set(changed), "Arm coverage mismatch")
    support = np.r_[0.0, 1 / np.log2(np.arange(2, 12))]
    first = {}
    for name, prompt in arms.items():
        s, c = scores[name], changed[name]
        require(s.shape == c.shape == (1024, 5) and c.dtype == np.bool_, "Invalid observations")
        require(
            np.isclose(s[..., None], support, atol=1e-12, rtol=0).any(-1).all(), "Invalid rank score"
        )
        ref = first.setdefault(prompt, name)
        require(
            np.array_equal(scores[ref], s) and np.array_equal(changed[ref], c), "Shared prompt mismatch"
        )
    require(not changed["default"].any(), "Default Top-10 changed")
    x = np.stack([scores[n].mean(axis=1) for n in names], axis=1)
    rng = np.random.default_rng(5363)
    b = np.vstack([x[rng.integers(1024, size=(100, 1024))].mean(axis=1) for _ in range(100)])
    report = {}
    for j, n in enumerate(names):
        result = dict(
            prompt=arms[n],
            ndcg10=float(x[:, j].mean()),
            top10_set_change_vs_default=float(changed[n].mean()),
        )
        for baseline in ("default", "simple", "alternative_fixed"):
            if baseline in arms:
                k = names.index(baseline)
                result["vs_" + baseline] = [
                    float((x[:, j] - x[:, k]).mean()),
                    *np.percentile(b[:, j] - b[:, k], [2.5, 97.5]).tolist(),
                ]
        report[n] = result
    return report


def verify_report(actual, expected):
    require(actual.keys() == expected.keys(), "Report arms differ")
    for name, row in actual.items():
        require(row.keys() == expected[name].keys(), "Report fields differ")
        for field, value in row.items():
            ref = expected[name][field]
            if field == "prompt":
                require(value == ref, "Prompt differs")
            else:
                np.testing.assert_allclose(value, ref, rtol=0, atol=1e-10, err_msg=f"{name}/{field}")


def tables(mode, pools, report):
    selection, held = [], []
    for pool, (train, dev) in pools.items():
        winner = max(dev, key=dev.get)
        second = challenger(dev)
        internal = None if pool == "fixed" else report[pool.replace("gepa", "internal")]["prompt"]
        for i, p in enumerate(dev):
            selection.append(
                [
                    mode,
                    pool,
                    i,
                    p,
                    len(p.split()),
                    f"{train[p]:.9f}",
                    f"{dev[p]:.9f}",
                    f"{dev[p] - dev[DEFAULT]:.9f}",
                    int(p == winner),
                    int(p == second),
                    "" if internal is None else int(p == internal),
                ]
            )
    for name, r in report.items():
        values = [r["ndcg10"], *r["vs_default"], r["top10_set_change_vs_default"]]
        held.append([mode, name, r["prompt"], *[f"{v:.8f}" for v in values]])
    return selection, held


def save_tables(out, selection, held):
    out.mkdir(parents=True, exist_ok=True)
    for name, header, rows in [
        (
            "selection.csv",
            "round,pool,position,prompt,words,search_ndcg10,dev_ndcg10,dev_delta_default,dev_winner,best_nondefault,gepa_internal_winner",
            selection,
        ),
        (
            "held.csv",
            "round,arm,prompt,ndcg10,delta_default,ci_low,ci_high,top10_set_change_vs_default",
            held,
        ),
    ]:
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(rows)


def replay(out):
    indices()
    pilot = read(RELEASE / "pilot" / "ready.json")["groups"]
    short = read(RELEASE / "short" / "ready.json")
    require(
        pilot == short["prior"]
        and all(pilot[k] == short["groups"][k] for k in ("train", "dev"))
        and len(set(pilot.values()) | set(short["groups"].values())) == 4,
        "Unexpected split reuse",
    )
    require(
        not out.resolve().is_relative_to(RELEASE.resolve()), "Keep outputs outside the evidence folder"
    )
    selection, held = [], []
    for mode in MODES:
        folder = RELEASE / mode
        spec, pools = choices(folder, mode)
        require(spec == read(folder / "freeze.json"), f"{mode} lock mismatch")
        with (
            np.load(folder / "paired.npz", allow_pickle=False) as scores,
            np.load(folder / "changed.npz", allow_pickle=False) as changed,
        ):
            report = summarize(spec["arms"], dict(scores), dict(changed))
        verify_report(report, read(folder / "report.json"))
        rows, results = tables(mode, pools, report)
        selection.extend(rows)
        held.extend(results)
        print(
            mode,
            "held-out default",
            round(report["default"]["ndcg10"], 6),
            "dev winners",
            [max(d, key=d.get) for _, d in pools.values()],
        )
    save_tables(out, selection, held)
    for name in ("selection.csv", "held.csv"):
        require((out / name).read_bytes() == (RELEASE / name).read_bytes(), f"{name} changed")
    print(f"Matched {len(selection)} candidate rows and {len(held)} held-out rows")
