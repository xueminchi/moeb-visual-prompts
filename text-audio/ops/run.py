"""Paired full-gallery retrieval experiment. Run one model/task per process, no query cache."""

import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from data import load

from moeb.adapters import jina_query
from moeb.assets import offline_snapshot, resolve
from moeb.config import MODELS, STUDY
from moeb.retrieval import encode_queries, native_encode, normalize


def groups(d):
    # Components of the query--positive graph for caption tasks. Text qrels can be graded.
    if not d.audio:
        return np.arange(len(d.qids))
    par = list(range(len(d.qids)))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    seen = {}
    for i, q in enumerate(d.qids):
        for did, v in d.qrels[q].items():
            if v > 0:
                par[root(i)] = root(seen.setdefault(did, i))
    return np.unique([root(i) for i in range(len(par))], return_inverse=True)[1]


def rank(z, g, d):
    import pytrec_eval

    index = np.array(sorted(range(len(d.docs)), key=lambda i: d.docs[i], reverse=True))
    gs = g[index]
    lookup = {d.docs[di]: i for i, di in enumerate(index)}
    rows = []
    ties = []
    values = []
    for start in range(0, len(z), 128):
        a = z[start : start + 128] @ gs.T
        if d.ignore:
            for i, qid in enumerate(d.qids[start : start + len(a)]):
                if qid in lookup:
                    a[i, lookup[qid]] = -np.inf
        order = np.argsort(-a, kind="stable")[:, :11]
        scores = np.take_along_axis(a, order, axis=1)
        rows.extend(index[order[:, :10]])
        ties.extend(scores[:, 9] == scores[:, 10])
        values.extend(scores[:, :10])
    top = np.array(rows)
    disc = 1 / np.log2(np.arange(2, 12))
    pred = {}
    ndcg = []
    hits = []
    pos = []
    for q, ids, s in zip(d.qids, top, values, strict=True):
        rel = d.qrels[q]
        ts = [d.docs[i] for i in ids]
        pred[q] = {did: float(v) for did, v in zip(ts, s, strict=True)}
        labels = np.array([rel.get(i, 0) for i in ts])
        ideal = sorted(rel.values(), reverse=True)[:10]
        ndcg.append(labels @ disc / (disc[: len(ideal)] @ ideal))
        hits.append(int(max(labels[:5]) > 0))
        pos.append(sum((1 << j) for j, y in enumerate(labels) if y > 0))
    check = pytrec_eval.RelevanceEvaluator(d.qrels, {"ndcg_cut.10"}).evaluate(pred)
    np.testing.assert_allclose(ndcg, [check[q]["ndcg_cut_10"] for q in d.qids], rtol=0, atol=1e-7)
    return (
        top,
        np.array(ndcg),
        np.array(hits, dtype="uint8"),
        np.array(ties),
        np.array(pos, dtype="uint16"),
    )


def main(model, key):
    out = Path(os.environ["LOG"])
    tmp = tempfile.TemporaryDirectory()
    if model != "clap":
        spec = MODELS[model]
        offline_snapshot(model, resolve(Path(os.environ["BASE"]) / "assets", model), Path(tmp.name))
    import mteb
    import torch
    from datasets import Dataset
    from mteb.models.model_implementations import google_embeddinggemma as eg

    torch.manual_seed(5363)
    np.random.seed(5363)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    d = load(key)
    if model == "clap":
        from mteb.models.model_implementations.clap_models import ClapZeroShotWrapper

        spec = json.load(open("snapshots/clap.json"))
        spec["revision"] = spec["sha"]
        enc = ClapZeroShotWrapper(str(Path("full/clap").resolve()), spec["sha"], device="cuda")
    else:
        meta = mteb.get_model_meta(spec["id"])
        assert spec["revision"] == meta.revision
        enc = meta.load_model(
            device="cuda:0", **({"use_image": False, "use_audio": d.audio} if model == "gemma" else {})
        )
    enc.model.eval()
    print("Model loaded", model, key, flush=True)
    bs = 8 if d.audio else 16
    if model in ["nano", "small"]:
        bs = 4 if d.audio else 8
    start = time.time()
    g = normalize(native_encode(enc, d.meta, d.corpus, "document", bs))
    assert len(g) == len(d.docs)
    print("Gallery", g.shape, time.time() - start, flush=True)
    log = dict(
        model=spec["id"],
        revision=spec["revision"],
        task=d.meta.name,
        dataset=dict(d.meta.dataset),
        n=len(d.qids),
        m=len(d.docs),
        ignore_same_id=d.ignore,
        n_shared_ids=len(set(d.docs) & set(d.qids)),
        labels=dict(Counter(v for rr in d.qrels.values() for v in rr.values())),
        duplicate_queries=len(d.qids) - len(set(d.queries["text"])),
        gallery_hash=hashlib.sha256(g.tobytes()).hexdigest(),
        arms={},
        versions={},
    )
    from importlib.metadata import version

    for pkg in [
        "torch",
        "numpy",
        "datasets",
        "transformers",
        "sentence-transformers",
        "pytrec-eval-terrier",
    ]:
        log["versions"][pkg] = version(pkg)
    default = eg.EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS.get(d.meta.name) or eg._task_type_instruction(
        d.meta
    )
    text = dict(D=default, P0="", **{f"P{i}": x for i, x in enumerate(d.inst, 1)})
    if model == "gemma":
        arms = ["D", "P0", "P1", "P2", "P3", "P4", "repeat", "prefix"]
    elif model == "clap":
        arms = ["D", "P1", "P2", "P3", "P4", "repeat", "prefix"]
    else:
        arms = ["D", "no_prefix", "matching", "both", "repeat"]
    vectors = {}
    tops = {}
    tokens = {}
    arr = {"cluster": groups(d), "reachable": d.reachable}
    batch = 32
    for arm in arms:
        label = ("P1" if model in ["gemma", "clap"] else "D") if arm == "repeat" else arm
        p = d
        if arm == "prefix":
            pref = [d.inst[0] + " " + x for x in d.queries["text"]]
            p = SimpleNamespace(meta=d.meta, queries=Dataset.from_dict(dict(id=d.qids, text=pref)))
        if model == "gemma":
            prompt = text["P0" if label == "prefix" else label]
            v, hashes = encode_queries(enc, p, spec, prompt, batch, native=(label == "D"))
            if arm == "repeat":
                assert hashes == tokens[label]
            else:
                assert all(
                    all(a != b for a, b in zip(hashes, h0, strict=True)) for h0 in tokens.values()
                )
                tokens[arm] = hashes
        elif model == "clap":
            prompt = "" if label in ["D", "prefix"] else text[label]
            mm = d.meta if not prompt else d.meta.model_copy(update={"prompt": {"query": prompt}})
            v = native_encode(enc, mm, p.queries, "query", batch)
            if arm == "prefix":
                tok = enc.processor.tokenizer
                lengths = [
                    len(x)
                    for x in tok(pref, truncation=False, padding=False, verbose=False)["input_ids"]
                ]
                arr["prefix_len"] = np.array(lengths)
                log["max_prefix_len"] = max(lengths)
        else:
            prompt = STUDY["jina"][label]
            v = jina_query(enc, p, batch, *prompt)
        v = normalize(v)
        t, n, h, b, positive = rank(v, g, d)
        print(
            arm, round(float(n.mean()), 6), round(float(h.mean()), 6), time.time() - start, flush=True
        )
        if arm == "repeat":
            np.testing.assert_allclose(v, vectors[label], rtol=1e-4, atol=1e-5)
            np.testing.assert_array_equal(t, tops[label])
            log["repeated"] = label
            log["repeat_max_error"] = float(np.max(np.abs(v - vectors[label])))
            continue
        if model == "clap" and arm.startswith("P"):
            np.testing.assert_array_equal(v, vectors["D"])
        log["arms"][arm] = dict(
            prompt=prompt, ndcg=float(n.mean()), hit5=float(h.mean()), boundary_ties=int(b.sum())
        )
        if arm in tokens:
            log["arms"][arm]["token_digest"] = hashlib.sha256("".join(tokens[arm]).encode()).hexdigest()
        vectors[arm] = v
        tops[arm] = t
        arr["ndcg_" + arm] = n
        arr["hit_" + arm] = h
        arr["ties_" + arm] = b
        arr["positive_" + arm] = positive
    for a, x in vectors.items():
        for r in ["P0", "D", "P1"] if model == "gemma" else ["D"]:
            if a == r:
                continue
            u = vectors[r]
            arr["dist_" + a + "_" + r] = 0.5 * ((x.astype(float) - u) ** 2).sum(1)
            arr["lost_" + a + "_" + r] = (
                10 - (tops[a][:, :, None] == tops[r][:, None, :]).any(2).sum(1)
            ).astype("uint8")
            arr["top1_" + a + "_" + r] = tops[a][:, 0] != tops[r][:, 0]
    np.savez_compressed(out / (model + "-" + key + ".npz"), **arr)
    (out / (model + "-" + key + ".json")).write_text(json.dumps(log, indent=2))
    print("verified", model, key, len(set(arr["cluster"])), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
