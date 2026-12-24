"""Validate the archived scores, ranked outputs and all published CSVs."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
observations = root / "evidence"
cfg = json.loads((root / "protocol.json").read_text())
if not __debug__:
    raise RuntimeError("Verification requires Python assertions.")


def verify_inputs():
    frozen = json.loads((root / "checksums.json").read_text())
    for file, expected in frozen.items():
        if hashlib.sha256((root / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed reference file {file}")
    with (observations / "pilot.csv").open() as f:
        pilot = {(row["task"], row["arm"]): row for row in csv.DictReader(f)}
    records = {}
    count = 0
    for key, task in cfg["tasks"].items():
        doc = json.loads((observations / (key + ".json")).read_text())
        records[key] = doc
        assert doc["task"] == "COCOModalEquiv" + task + "Retrieval"
        assert doc["model"] == cfg["model"] and doc["revision"] == cfg["data_sha"]
        assert doc["model_sha"] == "914f7f89142e33e77833254d9c9b90c3cef7303b"
        assert len(set(doc["ids"])) == len(doc["ids"]) == 120
        assert all([i.split("_")[-1] for i in doc[field]] == doc["ids"] for field in ("qs", "cs"))
        assert len(set(doc["token_hashes"].values())) == 14
        assert doc["repeat_tokens"]["same_order"] and doc["batch6_tokens"]["same_multiset"]
        assert doc["checks"]["repeat"]["max_abs"] == 0 and doc["checks"]["batch6"]["changed"] == 0
        templates = cfg["image_queries" if key.startswith("i") else "caption_queries"]
        expected = {"D": "search result", "E": ""}
        for i, t in enumerate(templates, 1):
            for tag, word in [("G", ""), ("S", "spoken "), ("W", "written ")]:
                expected[tag + str(i)] = t.replace("caption", word + "caption")
        assert doc["arms"] == expected
        with np.load(observations / (key + ".npz"), allow_pickle=False) as raw:
            for arm in expected:
                sim = raw["sim_" + arm]
                assert sim.shape == (120, 120) and np.isfinite(sim).all()
                order = np.array(
                    [
                        sorted(range(len(row)), key=lambda j: (row[j], doc["cs"][j]), reverse=True)
                        for row in sim
                    ]
                )
                np.testing.assert_array_equal(order[:, :10], raw["top_" + arm])
                ranks = np.argsort(order, axis=1).diagonal() + 1
                np.testing.assert_array_equal(ranks, raw["r_" + arm])
                score = np.where(ranks <= 10, 1 / np.log2(1 + ranks), 0.0)
                np.testing.assert_allclose(score, raw["n_" + arm], rtol=0, atol=1e-10)
                old = pilot[key, arm]
                assert round(float(score.mean()), 7) == float(old["ndcg10"])
                assert (ranks == 1).sum() == int(old["hits_at_1"])
                count += len(score)
    assert all(doc["ids"] == records["i2t"]["ids"] for doc in records.values())
    assert all(records[key]["vectors"] == records["i2t"]["vectors"] for key in ["i2a_h", "i2a_s"])
    assert all(
        records[key]["gallery_hash"] == records["t2i"]["gallery_hash"] for key in ["a2i_h", "a2i_s"]
    )
    assert count == 10080
    print(f"Verified {count:,} query rankings across 84 conditions and six directions.")


def verify_tables(dest):
    tables = list((root / "results").glob("*.csv"))
    assert {p.stem for p in tables} == {
        "summary",
        "conditions",
        "per_query",
        "comparisons",
        "primary",
        "secondary",
        "family",
    }
    string_cols = {
        "source_id",
        "query_id",
        "target_id",
        "top10",
        "instruction",
        "arm",
        "task",
        "contrast",
        "family",
    }
    for ref in tables:
        with ref.open() as a, (dest / "results" / ref.name).open() as b:
            left, right = csv.DictReader(a), csv.DictReader(b)
            assert left.fieldnames == right.fieldnames
            for i, (x, y) in enumerate(zip(left, right, strict=True), 1):
                for col in x:
                    if col in string_cols:
                        ok = x[col] == y[col]
                    else:
                        ok = math.isclose(float(x[col]), float(y[col]), abs_tol=1e-7, rel_tol=0)
                    if not ok:
                        raise ValueError(f"{ref.name}, row {i}, column {col} differs")
    print(f"Matched all {len(tables)} CSV tables at absolute tolerance 1e-7.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify_inputs()
    else:
        verify_tables(Path(sys.argv[1]))
