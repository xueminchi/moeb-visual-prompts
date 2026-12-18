"""Diagnostic inversion of T2A edges. This is not an official A2T benchmark run."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from run import groups, load, native_encode, normalize, offline_snapshot, rank, resolve


# Load the wrappers only after setting the process-local, offline model cache.
def main():
    key = sys.argv[1]
    part = int(sys.argv[2])
    count = int(sys.argv[3])
    model = "gemma"
    out = Path(os.environ["LOG"])
    tmp = tempfile.TemporaryDirectory()
    offline_snapshot(model, resolve(Path(os.environ["BASE"]) / "assets", model), Path(tmp.name))
    import mteb
    import torch
    from datasets import Dataset
    from mteb.models.model_implementations import google_embeddinggemma as eg

    from moeb.config import MODELS

    torch.set_num_threads(2)
    torch.manual_seed(5363)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    src = load(key)
    rev = {}
    by_text = {}
    for q, t in zip(src.qids, src.queries["text"], strict=True):
        did = by_text.setdefault(t, str(len(by_text)))
        for j, s in src.qrels[q].items():
            if s > 0:
                rev.setdefault(j, {})[did] = 1
    idx = [i for i, k in enumerate(src.docs) if k in rev]
    docs = list(by_text.values())
    allq = [src.docs[i] for i in idx]
    meta = src.meta.model_copy(update=dict(category="a2t", modalities=["audio", "text"]))
    meta = meta.model_copy(update={"name": src.meta.name.replace("T2A", "A2T")})
    d = SimpleNamespace(qrels=rev, docs=docs, qids=allq, ignore=False, audio=True, meta=meta)
    cl = groups(d)
    sel = np.array_split(np.arange(len(allq)), count)[part]
    d.qids = [allq[i] for i in sel]
    d.qrels = {i: rev[i] for i in d.qids}
    queries = src.corpus.select([idx[i] for i in sel])
    corpus = Dataset.from_dict(dict(id=docs, text=list(by_text)))
    print("reverse", key, part, len(allq), len(d.qids), len(docs), len(set(cl)), flush=True)
    enc = mteb.get_model_meta(MODELS[model]["id"]).load_model(
        device="cuda:0", use_audio=True, use_image=False
    )
    enc.model.eval()
    g = normalize(native_encode(enc, meta, corpus, "document", 64))
    default = eg.EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS.get(meta.name) or eg._task_type_instruction(meta)
    inst = dict(D=default, **json.load(open("reverse.json")))
    st = enc.model
    tokenizer = getattr(st[0].tokenizer, "tokenizer", st[0].tokenizer)
    prep = st.preprocess

    def go(arm):
        lab = "P1" if arm == "repeat" else arm
        value = inst[lab]
        dig = []

        def audit(inputs, *args, **kwargs):
            for item in inputs:
                assert item["text"] == f"task: {value} | query: ", str(item["text"])[:150]
            f = prep(inputs, *args, **kwargs)
            for row, mask in zip(f["input_ids"], f["attention_mask"], strict=True):
                ids = row[mask.bool()].tolist()
                s = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                assert " ".join(f"task: {value} | query:".split()) in " ".join(s.split()), s[:145]
                dig.append(hashlib.sha256(np.array(ids, dtype=np.int32).tobytes()).hexdigest())
            return f

        with patch.object(st, "preprocess", audit):
            if lab == "D":
                v = native_encode(enc, meta, queries, "query", 12)
            else:
                with (
                    patch.dict(eg.EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS, {meta.name: value}),
                    patch.object(eg, "_task_type_instruction", return_value=value),
                ):
                    v = native_encode(enc, meta, queries, "query", 12)
        assert len(dig) == len(sel)
        return normalize(v), dig

    arr = dict(cluster=cl[sel], index=sel)
    log = dict(
        key=key,
        part=part,
        count=count,
        n=len(allq),
        m=len(docs),
        omitted=len(src.docs) - len(allq),
        merged=len(src.qids) - len(docs),
        gallery_hash=hashlib.sha256(g.tobytes()).hexdigest(),
        prompts=inst,
    )
    emb = {}
    tops = {}
    inputs = {}
    for arm in [*inst, "repeat"]:
        z, tok = go(arm)
        t, n, h, b, pos = rank(z, g, d)
        print(arm, n.mean(), h.mean(), flush=True)
        if arm == "repeat":
            assert tok == inputs["P1"]
            np.testing.assert_array_equal(t, tops["P1"])
            log["repeat_max_error"] = float(np.max(np.abs(emb["P1"] - z)))
            continue
        assert all(not set(tok).intersection(v) for v in inputs.values())
        emb[arm] = z
        tops[arm] = t
        inputs[arm] = tok
        arr["ndcg_" + arm] = n
        arr["hit_" + arm] = h
    arr["dist"] = 0.5 * ((emb["P1"].astype(float) - emb["P0"]) ** 2).sum(1)
    arr["lost"] = 10 - (tops["P1"][:, :, None] == tops["P2"][:, None, :]).any(2).sum(1)
    np.savez_compressed(out / f"rev-{key}-{part}.npz", **arr)
    (out / f"rev-{key}-{part}.json").write_text(json.dumps(log, indent=2))
    print("verified", key, part, flush=True)


if __name__ == "__main__":
    main()
