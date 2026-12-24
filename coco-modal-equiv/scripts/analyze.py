"""Recalculate paired prompt contrasts from local per-query scores. No network."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1])
dest = Path(sys.argv[2]) / "results"
dest.mkdir(parents=True, exist_ok=True)
config = json.loads((root / "protocol.json").read_text())
keys = list(config["tasks"])
imgs = ["i2t", "i2a_h", "i2a_s"]
assert keys[:3] == imgs


def save(name, rows):
    with (dest / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


rng = np.random.default_rng(config["seed"])
boot = rng.multinomial(120, np.ones(120) / 120, size=config["bootstrap"]).astype(float) / 120


def intervals(v):
    return np.percentile(boot @ v, [2.5, 97.5])


def pflip(v):
    v = v[abs(v) > 1e-12]
    m = len(v)
    if not m:
        return 1.0
    test = abs(v.sum()) - 1e-10
    if m <= 18:
        signs = ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1) * 2 - 1
        return float((abs(signs @ v) >= test).mean())
    g = np.random.default_rng(config["seed"])
    n = sum(
        int((abs((2 * g.integers(0, 2, size=(4096, m), dtype=np.int16) - 1) @ v) >= test).sum())
        for i in range(50)
    )
    return (n + 1) / 204801


def contrast(key, label, diff):
    v = diff * 100
    lo, hi = intervals(v)
    return dict(
        task=key,
        contrast=label,
        delta_pp=v.mean(),
        ci_lo=lo,
        ci_hi=hi,
        wins=int((v > 1e-10).sum()),
        losses=int((v < -1e-10).sum()),
        unchanged=int((abs(v) <= 1e-10).sum()),
    )


def primary(key, v):
    return dict(
        **contrast(key, "S1-G1" if key in imgs else "paired interaction", v), p_raw=pflip(v), p_holm=1.0
    )


records = {}
data = {}
for k in keys:
    rec = json.loads((source / (k + ".json")).read_text())
    assert rec["revision"] == config["data_sha"] and len(set(rec["ids"])) == 120
    assert rec["checks"]["repeat"]["top10_changed"] == 0
    records[k] = rec
    with np.load(source / (k + ".npz")) as z:
        data[k] = {j: z[j] for j in z.files}
assert all(t["ids"] == records["i2t"]["ids"] for t in records.values())
print(
    "image query hashes identical across galleries",
    len({str(records[k]["vectors"]) for k in imgs}) == 1,
)
print("image document hashes identical", len({records[k]["gallery_hash"] for k in keys[3:]}) == 1)
print("checks", [(k, t["default"], t["checks"]) for k, t in records.items()])


def effect(k, i):
    a = data[k]
    return a["n_S" + str(i)] - a["n_G" + str(i)]


main = [primary(k, effect(k, 1)) for k in imgs]
main.extend(primary(k + " minus i2t", effect(k, 1) - effect("i2t", 1)) for k in imgs[1:])
adj = 0.0
for i, r in enumerate(sorted(main, key=lambda i: i["p_raw"])):
    adj = max(adj, r["p_raw"] * (len(main) - i))
    r["p_holm"] = min(1.0, adj)
save("primary", main)
for v in main:
    print("primary", *(round(x, 5) if isinstance(x, float) else x for x in v.values()))
tests = []
singles = []
summary = []
raw = []
info = []
for k in keys:
    a = data[k]
    rec = records[k]
    arms = rec["arms"]
    d = a["n_D"]
    m = rec["task_prompt"][0]

    def delta(x, y, a=a):
        left, right = a["top_" + x], a["top_" + y]
        overlap = (left[:, :, None] == right[:, None, :]).any(axis=2).sum(axis=1)
        return dict(
            change_first=float((left[:, 0] != right[:, 0]).mean()),
            change_set=float((overlap != 10).mean()),
            jaccard=float((overlap / (20 - overlap)).mean()),
            margin_delta=float((a["margin_" + x] - a["margin_" + y]).mean()),
        )

    def comp(x, y, a=a, k=k, delta=delta):
        return {**contrast(k, x + "-" + y, a["n_" + x] - a["n_" + y]), **delta(x, y)}

    v = np.stack([a[f"n_{m}{i}"] for i in range(1, 5)])
    meta = m + "1"
    diffs = np.stack([effect(k, i) for i in range(1, 5)])
    trials = contrast(k, "S-G avg", diffs.mean(axis=0))
    s = dict(
        task=k,
        n=120,
        base=100 * d.mean(),
        empty=100 * a["n_E"].mean(),
        official=100 * v[0].mean(),
        family=m,
        min4=100 * v.mean(axis=1).min(),
        max4=100 * v.mean(axis=1).max(),
        n_beating=int((v.mean(axis=1) > d.mean()).sum()),
        mean4=100 * v.mean(),
        S1_minus_G1=100 * diffs[0].mean(),
        mean_S_minus_G=trials["delta_pp"],
        mean_lo=trials["ci_lo"],
        mean_hi=trials["ci_hi"],
        G1=100 * a["n_G1"].mean(),
        S1=100 * a["n_S1"].mean(),
        W1=100 * a["n_W1"].mean(),
    )
    summary.append(s)
    print("scores", *[round(u, 3) if isinstance(u, float) else u for u in s.values()])
    for i in "1234":
        for x, y in [
            ("S" + i, "G" + i),
            ("S" + i, "W" + i),
            ("W" + i, "G" + i),
            ("G" + i, "D"),
            ("S" + i, "D"),
            ("W" + i, "D"),
        ]:
            tests.append(comp(x, y))
    tests.extend([comp("E", "D"), comp(meta, "E"), comp(m + "2", meta)])
    for b in ["GS", "GW", "SW"]:
        x, y = b[1], b[0]
        info.append(
            contrast(
                k,
                x + "-" + y + " mean4",
                np.mean([a["n_" + x + i] - a["n_" + y + i] for i in "1234"], axis=0),
            )
        )
    info.append(contrast(k, "family-D mean4", v.mean(axis=0) - d))
    for tag, p in arms.items():
        n = a["n_" + tag]
        r = a["r_" + tag]
        sim = a["sim_" + tag]
        assert np.isfinite(sim).all() and sim.shape == (120, 120)
        ordered = np.sort(sim, axis=1)[:, ::-1]
        np.testing.assert_allclose(np.where(r <= 10, 1 / np.log2(1 + r), 0), n)
        ties = ordered[:, 9] == ordered[:, 10]
        singles.append(
            dict(
                task=k,
                arm=tag,
                instruction=p,
                ndcg10=100 * n.mean(),
                hit1=100 * (r == 1).mean(),
                hit10=100 * (r <= 10).mean(),
                shift_from_empty=a["shift_" + tag + "_E"].mean(),
                shift_from_D=a["shift_" + tag + "_D"].mean(),
                mean_margin=a["margin_" + tag].mean(),
                tie_boundary=int(ties.sum()),
                tie_positive=int((((sim == np.diag(sim)[:, None]).sum(axis=1)) > 1).sum()),
            )
        )
        for j, q in enumerate(rec["ids"]):
            raw.append(
                dict(
                    task=k,
                    arm=tag,
                    source_id=q,
                    query_id=rec["qs"][j],
                    target_id=rec["cs"][j],
                    rank=int(r[j]),
                    ndcg10=n[j],
                    shift_empty=a["shift_" + tag + "_E"][j],
                    shift_default=a["shift_" + tag + "_D"][j],
                    margin=a["margin_" + tag][j],
                    top10=" ".join(rec["cs"][h] for h in a["top_" + tag][j]),
                )
            )
for k in imgs[1:]:
    info.append(
        contrast(
            k + " minus i2t",
            "S-G mean4 interaction",
            np.mean([effect(k, i) - effect("i2t", i) for i in range(1, 5)], axis=0),
        )
    )
save("summary", summary)
save("conditions", singles)
save("comparisons", tests)
save("per_query", raw)
save("secondary", info)
print("ties", sum(t["tie_boundary"] for t in singles), sum(t["tie_positive"] for t in singles))
extra = []
for k in keys:
    a = data[k]
    family = records[k]["task_prompt"][0]
    for prefix in "GSW":
        avg = np.mean([a["n_" + prefix + i] for i in "1234"], axis=0)
        extra.append(contrast(k, prefix + " avg - D", avg - a["n_D"]))
    sub = [
        r
        for r in tests
        if r["task"] == k
        and r["contrast"] in ["S1-G1", "S1-D", "G1-D", "S1-W1", "E-D", family + "2-" + family + "1"]
    ]
    for r in sub:
        if k in imgs:
            print(
                "check",
                k,
                r["contrast"],
                *[
                    round(r[z], 4)
                    for z in (
                        "delta_pp",
                        "ci_lo",
                        "ci_hi",
                        "wins",
                        "losses",
                        "change_set",
                        "change_first",
                        "margin_delta",
                    )
                ],
            )
save("family", extra)
