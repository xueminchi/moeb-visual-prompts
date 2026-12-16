"""Query hooks, exact retrieval and per-query diagnostics extracted from the visual runs."""

import hashlib
import json
import unicodedata
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def native_encode(enc, meta, dataset, role, batch_size):
    from mteb._create_dataloaders import create_dataloader
    from mteb.types import PromptType

    kind = PromptType.query if role == "query" else PromptType.document
    loader = create_dataloader(dataset, task_metadata=meta, prompt_type=kind, batch_size=batch_size)
    arr = enc.encode(
        loader,
        task_metadata=meta,
        prompt_type=kind,
        hf_subset="default",
        hf_split="test",
        batch_size=batch_size,
        show_progress_bar=False,
    )
    if hasattr(arr, "detach"):
        arr = arr.detach().float().cpu().numpy()
    return np.asarray(arr, dtype=np.float32)


def encode_docs(enc, data, batch):
    from mteb.models.modality_collators import FramesCollator

    frames = []
    original = FramesCollator.resample_video

    def capture(*args, **kwargs):
        pixels, meta = original(*args, **kwargs)
        frames.append([int(i) for i in meta["frames_indices"]])
        return pixels, meta

    with patch.object(FramesCollator, "resample_video", staticmethod(capture)):
        out = native_encode(enc, data.meta, data.corpus, "document", batch)
    if "video" in data.corpus.column_names:
        require(len(frames) == len(data.docs) and all(frames), "Missing sample index for a video")
    return out, frames


class UnidentifiableEmpty(ValueError):
    """Only the P0 condition may be removed on a demonstrated fallback."""


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).split())


def validate_render(text, caption, instruction, qwen):
    # Decode actual unpadded tokens, not the requested prompt in the config.
    if qwen:
        system = "<|im_start|>system\n" + instruction + "<|im_end|>"
        if system not in text and instruction == "":
            raise UnidentifiableEmpty("Qwen did not retain an explicitly empty system slot")
        require(
            system in text and text.count("<|im_start|>system") == 1,
            "System instruction lost or duplicated",
        )
        require("<|im_start|>user\n" + caption + "<|im_end|>" in text, "Caption changed or truncated")
    else:
        expected = normalized(f"task: {instruction} | query: {caption}")
        rendered = normalized(text)
        slot = normalized(f"task: {instruction} | query:")
        if not instruction and slot not in rendered:
            raise UnidentifiableEmpty("Gemma's empty instruction slot was not preserved")
        require(expected in rendered, "Instruction or caption changed or truncated")
        require(
            rendered.count("task:") == expected.count("task:")
            and rendered.count("| query:") == expected.count("| query:"),
            "Duplicated task prefix",
        )


def encode_queries(enc, data, spec, instruction, batch, *, native=False):
    """Audit the tensors that SentenceTransformer.encode actually feeds into forward.

    The engine length-sorts batches. Associate hashes by original caption, enforce
    multiplicities, then restore query-ID order (including duplicate captions).
    """
    qwen = spec["id"].startswith("Qwen/")
    st = enc.model
    tokenizer = getattr(st[0].tokenizer, "tokenizer", st[0].tokenizer)
    preprocess = st.preprocess
    captions = list(data.queries["text"])
    seen = Counter()
    hashes = {}

    def audited(inputs, *args, **kwargs):
        strings = [item if isinstance(item, str) else item["text"] for item in inputs]
        if qwen:
            batch_captions = strings
            if not instruction and not native:
                # Omitting system entirely activates the model's generic fallback.
                inputs = [
                    [{"role": "system", "content": ""}, {"role": "user", "content": s}] for s in strings
                ]
                kwargs["prompt"] = ""
        else:
            prefix = f"task: {instruction} | query: "
            if instruction == "" and any(not x.startswith(prefix) for x in strings):
                raise UnidentifiableEmpty("Gemma replaced or removed the empty slot")
            require(all(x.startswith(prefix) for x in strings), "Gemma query template changed")
            batch_captions = [x[len(prefix) :] for x in strings]
        features = preprocess(inputs, *args, **kwargs)
        ids = features["input_ids"]
        masks = features["attention_mask"]
        require(
            ids.ndim == 2 and ids.shape == masks.shape and len(ids) == len(strings),
            "Uninspectable token batch",
        )
        for caption, row, mask in zip(batch_captions, ids, masks, strict=True):
            tokens = row[mask.bool()].tolist()
            decoded = tokenizer.decode(
                tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            validate_render(decoded, caption, instruction, qwen)
            h = digest(json_bytes(tokens))
            require(hashes.setdefault(caption, h) == h, "Inconsistent tokens for duplicate caption")
            seen[caption] += 1
        return features

    with ExitStack() as ctx:
        ctx.enter_context(patch.object(st, "preprocess", audited))
        if not native and qwen:
            ctx.enter_context(patch.object(enc, "get_task_instruction", return_value=instruction))
        elif not native:
            from mteb.models.model_implementations import google_embeddinggemma as gemma

            ctx.enter_context(
                patch.dict(gemma.EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS, {data.meta.name: instruction})
            )
            # The wrapper uses "lookup(...) or fallback(...)" for an empty slot.
            ctx.enter_context(patch.object(gemma, "_task_type_instruction", return_value=instruction))
        out = native_encode(enc, data.meta, data.queries, "query", batch)
    require(seen == Counter(captions), "Query batch lost or repeated captions")
    return out, [hashes[s] for s in captions]


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), "Invalid embedding norm")
    return x / norms


@dataclass
class Ranking:
    top: np.ndarray
    values: np.ndarray
    rank: np.ndarray
    ndcg: np.ndarray
    tied: np.ndarray
    gap: np.ndarray
    alternate: np.ndarray


def score(q, gallery, docs, targets, verify=True):
    n = len(q)
    require(len(targets) == n and len(docs) == len(gallery) >= 20, "bad shape")
    m = len(docs)
    require(
        len(set(docs)) == m
        and all(g and len(g) == len(set(g)) and min(g) >= 0 and max(g) < m for g in targets),
        "invalid gold",
    )
    desc = np.array(sorted(range(m), key=lambda i: docs[i], reverse=True))
    ordered = gallery[desc]
    inv = np.argsort(desc)
    all_top = []
    all_val = []
    ranks = []
    scores = []
    discount = 1 / np.log2(np.arange(2, 12))
    for j in range(0, n, 512):
        a = q[j : j + 512] @ ordered.T
        require(np.isfinite(a).all(), "nonfinite")
        hits = targets[j : j + len(a)]
        row = np.arange(len(a))
        gold = np.zeros(a.shape, bool)
        for i, h in enumerate(hits):
            gold[i, inv[h]] = True
        # Most galleries have no boundary ties. Resolve the full boundary block by doc id.
        cut = np.argpartition(-a, 19, axis=1)[:, :20]
        v = np.take_along_axis(a, cut, axis=1)
        equal_cut = (a == v.min(axis=1)[:, None]).sum(1) > 1
        cut.sort(axis=1)
        pos = np.take_along_axis(
            cut, np.argsort(-np.take_along_axis(a, cut, axis=1), axis=1, kind="stable"), axis=1
        )
        if equal_cut.any():
            pos[equal_cut] = np.argsort(-a[equal_cut], axis=1, kind="stable")[:, :20]
        val = np.take_along_axis(a, pos, axis=1)
        top = desc[pos]
        best = np.argmax(np.where(gold, a, -np.inf), axis=1)
        bestval = a[row, best, None]
        rank = (
            1 + (a > bestval).sum(1) + ((a == bestval) & (np.arange(m)[None, :] < best[:, None])).sum(1)
        )
        ideal = discount.cumsum()[np.minimum(10, gold.sum(1)) - 1]
        ndcg = (np.take_along_axis(gold, pos[:, :10], axis=1) * discount).sum(1) / ideal
        if verify:
            import pytrec_eval

            rel = {str(i): {docs[d]: 1 for d in h} for i, h in enumerate(hits)}
            results = {
                str(i): dict(zip((docs[d] for d in t), map(float, s), strict=True))
                for i, (t, s) in enumerate(zip(top, val, strict=True))
            }
            checked = pytrec_eval.RelevanceEvaluator(rel, {"ndcg_cut.10"}).evaluate(results)
            np.testing.assert_allclose(
                ndcg, [checked[str(i)]["ndcg_cut_10"] for i in row], rtol=0, atol=1e-7
            )
        all_top.append(top)
        all_val.append(val)
        ranks.append(rank)
        scores.append(ndcg)
    top = np.concatenate(all_top)
    val = np.concatenate(all_val)
    return Ranking(
        top,
        val,
        np.concatenate(ranks),
        np.concatenate(scores),
        (np.diff(val[:, :11], axis=1) == 0).any(1),
        val[:, 9] - val[:, 10],
        top[:, :10],
    )


def stats(a, b, gold):
    a = a[:, :10]
    b = b[:, :10]
    ha = (a[:, :, None] == gold[:, None, :]).any(2)
    hb = (b[:, :, None] == gold[:, None, :]).any(2)
    discount = 1 / np.log2(np.arange(2, 12))
    denom = discount.cumsum()[np.minimum((gold >= 0).sum(1), 10) - 1]
    sa = (ha * discount).sum(1) / denom
    sb = (hb * discount).sum(1) / denom
    keep = (ha == hb).all(1) & ha.any(1)
    oldlost = ~(a[:, :, None] == b[:, None, :]).any(2)
    loss = oldlost.sum(1)
    same_head = (a[:, 0] == b[:, 0]) & ha[:, 0]
    return dict(
        changed=loss > 0,
        fixed=keep,
        fixed_changed=(loss > 0) & keep,
        loss=loss,
        top1=a[:, 0] != b[:, 0],
        delta=sb - sa,
        sa=sa,
        sb=sb,
        jaccard=(10 - loss) / (10 + loss),
        top5_exit=oldlost[:, :5].any(1),
        only_tenth=(loss == 1) & oldlost[:, 9],
        ok_first=same_head,
        miss=~ha.any(1) & ~hb.any(1),
    )
