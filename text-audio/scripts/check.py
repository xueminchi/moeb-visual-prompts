"""Executable assertions supporting the reported sample counts, arms and contrasts."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def table(k):
    return list(csv.DictReader(open("results/" + k + ".csv")))


for line in Path("frozen.sha256").read_text().splitlines():
    h, file = line.split()
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == h
a = table("main")
s = table("familywise")
assert len(a) == 12 and sum(int(r["n"]) for r in a) == 46621
assert all(float(r["D"]) > max(float(r[t]) for t in ["P0", "P1", "P2", "P3", "P4"]) for r in a)
clotho = next(r for r in a if r["task"] == "Clotho v2")
with np.load("evidence/gemma-clo.npz", allow_pickle=False) as data:
    assert len(data["lost_P2_P1"]) == int(clotho["n"]) == 5225
    assert np.count_nonzero(data["lost_P2_P1"]) == 4033
    assert np.count_nonzero(data["top1_P2_P1"]) == 951
    assert abs(float(clotho["changed"]) - 4033 / 5225) < 1e-12
    difference = (data["ndcg_P2"] - data["ndcg_P1"]).mean()
    assert round(difference, 4) == 0.0004
    assert abs(float(clotho["p2_delta"]) - difference) < 1e-12
assert sum(float(r["vs_default_hi"]) < 0 for r in a) == 11
assert (
    sum(float(r["delta"]) > 0 for r in a) == 4
    and sum(float(r["delta_lo"]) > 0 for r in a) == 2
    and sum(float(r["delta_hi"]) < 0 for r in a) == 4
)
assert all(abs(float(r["changed"]) - float(r["changed_untied"])) < 0.004 for r in a)
assert len(s) == 48 and all(float(r["delta"]) < 0 for r in s)
freq = Counter(r["task"] for r in s if float(r["bonf_hi"]) < 0)
assert sum(freq.values()) == 37 and sum(v == 4 for v in freq.values()) == 7
assert all(r["contrast"].endswith("-D") for r in s)
assert len(table("conditions")) == 72 and len(table("wording")) == 36
assert len(table("audio_query")) == 3 and sum(int(r["clips"]) for r in table("audio_query")) == 2321
assert all(
    float(r["P0"]) > max(float(r[t]) for t in ["D", "P1", "P2", "P3", "P4"])
    for r in table("audio_query")
)
assert all(
    float(r["D"]) > max(float(r[t]) for t in ["P0", "P1", "P2", "P3", "P4"])
    for r in table("audio_hit5")
)
assert Counter(r["model"] for r in table("models")) == dict(
    gemma=9, nano=36, small=36, clip=15, clap=15
)
for r in table("models"):
    if r["model"] in ("nano", "small"):
        assert float(r["delta"]) < 0
    if r["model"] in ("clip", "clap"):
        if r["condition"] == "prefix":
            assert float(r["delta_untruncated"]) < 0
        else:
            assert float(r["changed"]) == float(r["shift"]) == float(r["delta"]) == 0
audit = json.load(open("evidence/audit.json"))
assert audit["audio_query"]["same_order"] and audit["audio_query"]["same_pairs"]
assert int(table("arguana_sensitivity")[0]["excluded"]) == audit["arg"]["missing"] == 5
assert sum(audit[k]["n"] for k in ["nf", "arg", "sci", "mac", "au", "clo"]) == 12049
for k, (name, *sent) in json.load(open("prompts.json")).items():
    for m in ["gemma", "nano", "small"] + (["clap"] if k in ["clo", "au", "mac"] else []):
        d = json.load(open("evidence/" + m + "-" + k + ".json"))
        assert d["n"] == audit[k]["n"] and d["m"] == audit[k]["doc_n"] and d["task"] == name
        assert d["dataset"]["revision"] == json.load(open("snapshots/" + k + ".json"))["sha"]
        if m == "gemma":
            assert d["repeated"] == "P1" and d["repeat_max_error"] == 0
            assert len({v["token_digest"] for v in d["arms"].values()}) == 7
            assert [d["arms"]["P" + str(i)]["prompt"] for i in range(1, 5)] == sent
        for arm, v in d["arms"].items():
            with np.load("evidence/" + m + "-" + k + ".npz", allow_pickle=False) as f:
                assert abs(v["ndcg"] - f["ndcg_" + arm].mean()) < 1e-10
                assert abs(v["hit5"] - f["hit_" + arm].mean()) < 1e-10
print(
    "Verified 12 tasks, 46,621 text queries, 2,321 derived audio queries, 48 comparisons and 111 control rows."
)
