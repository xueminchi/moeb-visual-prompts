"""Independent COCOModalEquiv run. Direct MTEB wrapper calls, fixed full gallery."""

import hashlib
import json
import os
import sys
import tempfile
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from moeb.assets import check, offline_snapshot, resolve
from moeb.config import MODELS
from moeb.retrieval import native_encode, normalize

key = sys.argv[1]
out = Path(os.environ["LOG"])
out.mkdir(exist_ok=True, parents=True)
cfg = json.loads(Path("protocol.json").read_bytes())
spec = MODELS["gemma"]


def sha(x):
    return hashlib.sha256(x).hexdigest()


assert (
    sha(Path("protocol.json").read_bytes())
    == "831132945bc1530eef1220336713f4ba3fe2e92b7be3b039ab9a01443c9f24ce"
)
tmp = tempfile.TemporaryDirectory()
os.environ["HF_DATASETS_CACHE"] = str(
    Path(os.environ.get("TMPDIR", str(out.resolve()))) / ("data-" + key)
)
offline_snapshot("gemma", resolve(Path(os.environ["BASE"]) / "assets", "gemma"), Path(tmp.name))

# Import only after setting the isolated, pinned Hugging Face cache.
import mteb  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import pytrec_eval  # noqa: E402
import torch  # noqa: E402
from datasets import Audio, Dataset, Image  # noqa: E402
from mteb.models.model_implementations import google_embeddinggemma as eg  # noqa: E402

start = time.time()
torch.set_num_threads(2)
torch.manual_seed(5363)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
np.random.seed(5363)
task = mteb.get_task("COCOModalEquiv" + cfg["tasks"][key] + "Retrieval")
meta = task.metadata
assert (
    meta.dataset["revision"] == cfg["data_sha"]
    and meta.dataset["name"] == key
    and not task.ignore_identical_ids
)
im = key.startswith("i")
mode = "S" if "_" in key else "G"
src = Path("full/coco")
manifest = json.loads(Path("snapshots/coco.json").read_text())
assert manifest["sha"] == cfg["data_sha"] and manifest["id"] == meta.dataset["path"]


def file(which):
    (f,) = (src / (key + "-" + which)).glob("test-*.parquet")
    (item,) = [row for row in manifest["siblings"] if row["rfilename"] == f.relative_to(src).as_posix()]
    check(f, item["size"], item.get("lfs", {}).get("sha256", item["blobId"]))
    return f


def data(which):
    z = Dataset.from_parquet(str(file(which)))
    (col,) = set(z.column_names) - {"id"}
    assert len(z) == len(set(z["id"])) == 120
    if col == "image" and not isinstance(z.features[col], Image):
        z = z.cast_column(col, Image())
    if col == "audio" and not isinstance(z.features[col], Audio):
        z = z.cast_column(col, Audio())
    ix = sorted(range(len(z)), key=lambda i: str(z["id"][i]).split("_")[-1])
    return z.select(ix), col


q, qcol = data("queries")
c, ccol = data("corpus")
qs = list(q["id"])
cs = list(c["id"])
r = pq.read_table(file("qrels")).to_pylist()
assert len(r) == 120 and all(x["score"] == 1 for x in r)
assert set(zip(qs, cs, strict=True)) == {(x["query-id"], x["corpus-id"]) for x in r}
ids = [s.split("_")[-1] for s in qs]
assert ids == [s.split("_")[-1] for s in cs] and len(set(ids)) == 120
qrels = {i: {j: 1} for i, j in zip(qs, cs, strict=True)}
print("data", meta.name, qcol, ccol, len(q), len(c), flush=True)
mm = mteb.get_model_meta(spec["id"])
assert mm.revision == spec["revision"]
enc = mm.load_model(device="cuda:0", use_audio=True, use_image=True)
enc.model.eval()
default = eg.EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS.get(meta.name) or eg._task_type_instruction(meta)
inst = {"D": default, "E": ""}
for i, v in enumerate(cfg["image_queries" if im else "caption_queries"], 1):
    assert v.count("caption") == 1
    for a, ad in [("G", ""), ("S", "spoken "), ("W", "written ")]:
        inst[a + str(i)] = v.replace("caption", ad + "caption")
assert inst[mode + "1"] == meta.prompt["query"]
assert len(set(inst.values())) == len(inst)
print("model", mm.revision, default, time.time() - start, flush=True)
bs = 12
g = normalize(native_encode(enc, meta, c, "document", bs))


def digest(x):
    return sha(x.astype("float32").tobytes())


rec = dict(
    task=meta.name,
    revision=meta.dataset["revision"],
    model=spec["id"],
    model_sha=mm.revision,
    task_prompt=mode + "1",
    default=default,
    arms=inst,
    ids=ids,
    qs=qs,
    cs=cs,
    gallery_hash=digest(g),
    hardware=torch.cuda.get_device_name(),
    media_first=getattr(enc, "media_first", None),
    bs=bs,
    wrapper_sha=sha(Path(eg.__file__).read_bytes()),
    versions={
        p: version(p) for p in ["torch", "numpy", "datasets", "transformers", "sentence-transformers"]
    },
    token_hashes={},
    vectors={},
    checks={},
)
assert not rec["media_first"]
st = enc.model
tok = getattr(st[0].tokenizer, "tokenizer", st[0].tokenizer)
prep = st.preprocess


def generate(k, b):
    val = inst[k]
    toks = []
    lengths = []

    def audit(inputs, *a, **kw):
        for x in inputs:
            assert x["text"].startswith(f"task: {val} | query:"), repr(x["text"][:125])
        f = prep(inputs, *a, **kw)
        for row, mask in zip(f["input_ids"], f["attention_mask"], strict=True):
            nums = row[mask.bool()].tolist()
            s = tok.decode(nums, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            assert " ".join(f"task: {val} | query:".split()) in " ".join(s.split()), s[:160]
            lengths.append(len(nums))
            toks.append(sha(np.asarray(nums, dtype=np.int32).tobytes()))
        return f

    with ExitStack() as stack:
        stack.enter_context(patch.object(st, "preprocess", audit))
        if k != "D":
            stack.enter_context(patch.dict(eg.EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS, {meta.name: val}))
            stack.enter_context(patch.object(eg, "_task_type_instruction", return_value=val))
        z = normalize(native_encode(enc, meta, q, "query", b))
    assert len(toks) == len(q)
    return z, sha("".join(toks).encode()), toks, lengths


arr = {}
vectors = {}
ix = np.array(sorted(range(len(cs)), key=lambda j: cs[j], reverse=True))


def rank(z):
    sim = z @ g.T
    assert np.isfinite(sim).all()
    order = ix[np.argsort(-sim[:, ix], axis=1, kind="stable")]
    ranks = np.argmax(order == np.arange(len(q))[:, None], axis=1) + 1
    n = np.where(ranks <= 10, 1 / np.log2(ranks + 1), 0.0)
    pred = {qi: {cs[j]: float(sim[i, j]) for j in order[i, :10]} for i, qi in enumerate(qs)}
    py = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(pred)
    np.testing.assert_allclose(n, [py[v]["ndcg_cut_10"] for v in qs], atol=1e-8)
    return sim, order, ranks, n


main_ts, main_lengths = [], []
for k in [*inst, "repeat", "batch6"]:
    lab = k if k in inst else "S1"
    z, th, ts, lens = generate(lab, 6 if k == "batch6" else bs)
    sim, order, ranks, n = rank(z)
    print(
        key, k, round(n.mean(), 7), int((ranks == 1).sum()), round(time.time() - start, 1), flush=True
    )
    if k not in inst:
        from collections import Counter

        if k == "repeat":
            assert th == rec["token_hashes"][lab]
        # Processing order may differ with batch size, keep both comparisons for diagnostics.
        rec[k + "_tokens"] = dict(
            same_order=(th == rec["token_hashes"][lab]),
            same_multiset=sorted(ts) == sorted(main_ts),
            unmatched=sum((Counter(ts) - Counter(main_ts)).values()),
            lengths=sorted(Counter(lens).items()),
            main_lengths=sorted(Counter(main_lengths).items()),
        )
        rec["checks"][k] = dict(
            max_abs=float(abs(z - vectors[lab]).max()),
            delta=float((n - arr["n_S1"]).mean()),
            changed=int((ranks != arr["r_S1"]).sum()),
            top10_changed=int((order[:, :10] != arr["top_S1"]).any(axis=1).sum()),
        )
        if k == "repeat":
            np.testing.assert_array_equal(order[:, :10], arr["top_S1"])
        continue
    assert th not in rec["token_hashes"].values()
    if k == "S1":
        main_ts, main_lengths = ts, lens
    rec["token_hashes"][k] = th
    rec["vectors"][k] = digest(z)
    vectors[k] = z
    arr["n_" + k] = n
    arr["r_" + k] = ranks
    arr["top_" + k] = order[:, :10]
    arr["sim_" + k] = sim
    cand = sim.copy()
    np.fill_diagonal(cand, -np.inf)
    arr["margin_" + k] = np.diag(sim) - cand.max(axis=1)
for k, z in vectors.items():
    for b in ["D", "E"] + (["G" + k[1]] if k.startswith(("S", "W")) else []):
        arr["shift_" + k + "_" + b] = 0.5 * ((z.astype(float) - vectors[b].astype(float)) ** 2).sum(
            axis=1
        )
assert rec["gallery_hash"] == digest(g)
np.savez_compressed(out / (key + ".npz"), **arr)
rec["secs"] = time.time() - start
(out / (key + ".json")).write_text(json.dumps(rec, indent=2))
print("done", key, rec["checks"])
