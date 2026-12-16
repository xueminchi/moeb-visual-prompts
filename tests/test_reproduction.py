import csv
import hashlib
import json

import numpy as np
import pytest

from moeb.analysis import prefix
from moeb.assets import check
from moeb.bootstrap import cluster_ci
from moeb.config import FILES, MODELS, PROMPTS, ROOT, STUDY, TASKS, instruction
from moeb.evidence import reduce_vectors, summarize_ranks
from moeb.report import load, report, verify
from moeb.retrieval import normalize, score, stats, validate_render


def test_files_and_coverage():
    verify()
    assert len(STUDY["partitions"]) == 27
    assert set(FILES) == set(MODELS) | set(TASKS)
    assert sum(t["n_queries"] for t in TASKS.values()) == 34572
    for key, t in TASKS.items():
        p = PROMPTS[t["id"]]
        assert p["P1"] == p["D_qwen"] == t["P1"]
        assert instruction("gemma", key, "D") == "search result"
        assert instruction("gemma", key, "period") + "." == p["P1"]
        assert p["P0"] == "" and len({p[f"P{i}"] for i in range(9)}) == 9


@pytest.mark.parametrize("model,task", [x.split("-") for x in STUDY["partitions"]])
def test_evidence(model, task):
    cell = model + "-" + task
    stage, docs, z = load(ROOT / "evidence" / (cell + ".npz"), cell, True)
    assert stage == "replay" and docs == TASKS[task]["n_documents"]
    assert not any(k.endswith("_top") or "caption" in k for k in z)
    if model == "qwen":
        np.testing.assert_array_equal(z["D_score"], z["P1_score"])
    if model == "clip":
        assert not z["P1_loss"].any()
    if model == "gemma":
        assert z["D_score"].mean() > z["P1_score"].mean()


def test_binary_multilabel_and_replacement():
    a = np.arange(10)[None, :]
    b = a.copy()
    b[0, -1] = 19
    z = stats(a, b, np.array([[0, 2, -1]]))
    assert z["loss"].item() == 1 and z["fixed"].item() and z["only_tenth"].item()
    assert z["jaccard"].item() == pytest.approx(9 / 11)
    assert z["sa"].item() == pytest.approx(1.5 / (1 + 1 / np.log2(3)))
    assert z["delta"].item() == 0
    reorder = stats(a, a[:, ::-1], np.array([[0]]))
    assert not reorder["changed"].item() and reorder["top1"].item()


def test_tie_at_cutoff_and_score():
    docs = [str(i) for i in range(25)]
    r = score(np.ones((1, 2)), np.ones((25, 2)), docs, [[9, 8]], verify=False)
    assert [docs[i] for i in r.top[0]] == sorted(docs, reverse=True)[:20]
    assert r.ndcg[0] == pytest.approx(1) and r.gap[0] == 0


def test_raw_embedding_to_scores():
    g = np.eye(32, dtype=np.float32)
    q = g[:3]
    v = {k: q for k in ("D", "P1", "P2", "P3", "P4", "repeat")}
    v["prefix"] = g[7:10]
    z = reduce_vectors(
        "clip",
        np.arange(3),
        [[0], [1], [2]],
        list(map(str, range(32))),
        g,
        v,
        np.zeros(3, bool),
        verify=False,
    )
    assert np.all(z["D_score"] == 1)
    assert np.all(z["prefix_shift"] == 1)
    v["repeat"] = v["prefix"]
    with pytest.raises(AssertionError):
        reduce_vectors(
            "clip", np.arange(3), [[0], [1], [2]], list(map(str, range(32))), g, v, None, verify=False
        )


def test_corrupt_ranks_and_vectors():
    with pytest.raises(ValueError):
        summarize_ranks("clip", [0], np.array([[0]]), {"P1": np.zeros((1, 10), int)}, {}, {})
    with pytest.raises(ValueError):
        normalize(np.zeros((1, 8)))


def test_actual_prompt_slots():
    validate_render("task:  | query: hi", "hi", "", False)
    validate_render("<|im_start|>system\n<|im_end|><|im_start|>user\nhi<|im_end|>", "hi", "", True)
    with pytest.raises(ValueError):
        validate_render("task: search result | query: hi", "hi", "", False)
    with pytest.raises(ValueError):
        validate_render("hi", "hi", "find", True)


def test_bootstrap_query_weights():
    a = cluster_ci(dict(score=np.array([0.0, 0.0, 1.0])), ["a", "a", "b"], 1000, 5363)
    assert a["score"]["mean"] == pytest.approx(1 / 3)
    assert a["score"]["ci95"] == [0, 1]


def test_invalid_asset(tmp_path):
    p = tmp_path / "sample"
    p.write_bytes(b"abc")
    check(p, 3, hashlib.sha256(b"abc").hexdigest())
    check(p, 3, hashlib.sha1(b"blob 3\0abc").hexdigest())
    with pytest.raises(ValueError):
        check(p, 3, "0" * 64)


def test_unpaired_rows_fail():
    a = dict(cluster=np.arange(4), truncated=np.zeros(4, bool))
    with pytest.raises(ValueError, match="Unpaired"):
        prefix("coco", {"clip": a, "gemma": dict(a, cluster=np.arange(4)[::-1])}, {"checks": []}, 10)


def test_published_coco_table(tmp_path):
    report(ROOT / "evidence", tmp_path, 20, True)
    with (tmp_path / "prefix_answers.csv").open() as f:
        rows = {
            r["model"]: float(r["gain"])
            for r in csv.DictReader(f)
            if r["task"] == "coco" and r["sample"] == "full"
        }
    assert {m: round(x, 4) for m, x in rows.items()} == dict(clip=-0.0855, gemma=-0.0586, qwen=0.0026)
    with (tmp_path / "task_answers.csv").open() as f:
        pairs = {(r["model"], r["task"]): r for r in csv.DictReader(f)}
    for m, shift, gain in [("gemma", 0.0506, -0.0362), ("qwen", 0.0559, 0.0103)]:
        row = pairs[m, "coco"]
        assert (round(float(row["shift"]), 4), round(float(row["gain"]), 4)) == (shift, gain)
    assert pairs["gemma", "mars"]["rank_by_shift"] == "1"
    assert round(float(pairs["gemma", "mars"]["gain"]), 4) == -0.0421


def test_tampered_run_fails(tmp_path):
    f = tmp_path / "clip-flickr.npz"
    f.write_bytes(b"changed")
    f.with_suffix(".json").write_text(json.dumps({"cell": f.stem, "sha256": "incorrect"}))
    with pytest.raises(ValueError, match="mismatch"):
        load(f, f.stem, False)
