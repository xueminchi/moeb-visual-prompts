"""Run one model-task cell on one device, replaying original partition boundaries serially."""

import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .assets import offline_snapshot, resolve
from .config import MODELS, SEED, STUDY, TASKS, TEXT, arms, instruction
from .evidence import reduce_vectors
from .retrieval import encode_queries, native_encode, normalize, require


def encode(enc, model, key, part):
    from .adapters import jina_query

    batch = STUDY["query_batch_size"].get(model, 32)
    repeat = "P1" if model in TEXT or model == "clip" else "D"
    rows = {}
    hashes = {}
    mask = None
    for arm in [*arms(model), "repeat", *(["period"] if model in TEXT else [])]:
        label = repeat if arm == "repeat" else arm
        if model in TEXT:
            value, tok = encode_queries(
                enc, part, MODELS[model], instruction(model, key, label), batch, native=label == "D"
            )
            if arm == "repeat" or (model == "qwen" and label == "P1"):
                require(tok == hashes[repeat if arm == "repeat" else "D"], "Repeated input mismatch")
            else:
                for old in hashes.values():
                    require(
                        all(x != y for x, y in zip(tok, old, strict=True)),
                        f"Rendered prompt collision for {arm}",
                    )
            hashes[arm] = tok
        elif model == "clip":
            meta = (
                part.meta
                if label == "D"
                else part.meta.model_copy(update={"prompt": {"query": instruction(model, key, label)}})
            )
            value = native_encode(enc, meta, part.queries, "query", batch)
        else:
            value = jina_query(enc, part, batch, *STUDY["jina"][label])
        rows[arm] = normalize(value)
    np.testing.assert_allclose(rows[repeat], rows["repeat"], rtol=1e-4, atol=1e-5)
    if model == "clip":
        for k in arms(model):
            np.testing.assert_array_equal(rows[k], rows["D"])
    if model in (*TEXT, "clip") and TASKS[key]["modality"] == "text_to_image":
        from dataclasses import replace

        from datasets import Dataset

        text = list(part.queries["text"])
        prefix = [instruction(model, key, "P1") + " " + s for s in text]
        changed = replace(part, queries=Dataset.from_dict(dict(id=part.qids, text=prefix)))
        mask = np.zeros(len(text), bool)
        if model == "clip":
            tok = enc.processor.tokenizer
            require(tok.model_max_length == 77, "CLIP context length changed")
            for seq in [text, prefix]:
                lengths = [
                    len(t)
                    for t in tok(seq, truncation=False, padding=False, verbose=False)["input_ids"]
                ]
                mask |= np.asarray(lengths) > 77
            value = native_encode(enc, part.meta, changed.queries, "query", batch)
        else:
            value, _ = encode_queries(enc, changed, MODELS[model], "", batch)
        rows["prefix"] = normalize(value)
    return rows, mask


def run(model, key, assets, destination, pilot):
    from .config import ROOT
    from .retrieval import digest

    name = model + "-" + key
    target = destination / (name + ".npz")
    require(name in STUDY["partitions"], "Unsupported model-task combination")
    require(not target.exists(), f"{target} already exists. Choose a fresh output directory.")
    source = resolve(assets, model)
    directory = resolve(assets, key)
    destination.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        offline_snapshot(model, source, Path(tmp))
        import mteb
        import torch

        from .adapters import documents
        from .data import split

        require(torch.cuda.is_available(), "Model inference needs CUDA")
        torch.manual_seed(SEED)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        spec = MODELS[model]
        meta = mteb.get_model_meta(spec["id"])
        require(meta.revision == spec["revision"], "Model revision mismatch")
        kwargs = {"use_audio": False, "use_image": True} if model == "gemma" else {}
        enc = meta.load_model(device="cuda:0", **kwargs)
        enc.model.eval()
        if model == "gemma":
            require(
                enc.fps == 1 and enc.max_frames == 56 and not enc.model._can_flatten_inputs(),
                "Gemma settings changed",
            )
        if model == "qwen":
            require(
                enc.fps == 1 and enc.max_frames == 64 and enc.min_frames == 4, "Qwen settings changed"
            )
        if model in ("nano", "small"):
            require(enc.num_frames == 32 and enc.fps is None, "Jina settings changed")
        parts = 1 if pilot else STUDY["partitions"][name]
        video = TASKS[key]["modality"] == "text_to_video"
        batch = 1 if video else (4 if model == "qwen" else 8)
        arrays = []
        galleries = []
        clips = []
        ids = []
        qids = []
        targets = []
        clusters = []
        frames = []
        for j in range(parts):
            part = split(STUDY, key, pilot, directory, j, parts)
            print(
                name,
                j + 1,
                "/",
                parts,
                len(part.qids),
                "queries",
                len(part.docs),
                "documents",
                flush=True,
            )
            gallery, fr = documents(model, enc, part, batch, STUDY, key)
            galleries.append(normalize(gallery))
            vectors, mask = encode(enc, model, key, part)
            arrays.append(vectors)
            if mask is not None:
                clips.append(mask)
            qids += part.qids
            ids += part.docs
            targets += part.positives
            clusters += part.clusters
            frames += list(map(len, fr))
        reference = split(STUDY, key, pilot, directory, decode=False)
        require(
            (qids, ids, targets, clusters)
            == (reference.qids, reference.docs, reference.positives, reference.clusters),
            "Partition order changed",
        )
        if video:
            require(len(frames) == len(ids) and min(frames) > 0, "Video missing frames")
        index = {s: i for i, s in enumerate(ids)}
        gold = [[index[d] for d in row] for row in targets]
        vectors = {k: np.concatenate([z[k] for z in arrays]) for k in arrays[0]}
        require(
            all(v.shape == (len(qids), spec["dimensions"]) for v in vectors.values()),
            "Bad vector shape",
        )
        out = reduce_vectors(
            model,
            np.unique(clusters, return_inverse=True)[1],
            gold,
            ids,
            np.concatenate(galleries),
            vectors,
            np.concatenate(clips) if clips else None,
        )
        tmpout = target.with_suffix(".part")
        with tmpout.open("wb") as f:
            np.savez_compressed(f, **out)
        meta = dict(
            cell=name,
            stage="pilot" if pilot else "full",
            queries=len(qids),
            gallery=len(ids),
            parts=parts,
            model=spec["revision"],
            dataset=TASKS[key]["revision"],
            device=torch.cuda.get_device_name(),
            versions={
                k: version(k)
                for k in ["mteb", "torch", "transformers", "datasets", "sentence-transformers", "numpy"]
            },
            config={p.name: digest(p.read_bytes()) for p in (ROOT / "config").glob("*") if p.is_file()},
            sha256=digest(tmpout.read_bytes()),
        )
        target.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        tmpout.replace(target)
        print("Verified", target, flush=True)
