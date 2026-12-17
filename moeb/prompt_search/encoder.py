"""Run both models locally. A scorer owns one gallery and a prompt-keyed query cache."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from moeb.assets import offline_snapshot, resolve
from moeb.config import MODELS, STUDY, TASKS
from moeb.retrieval import encode_queries, native_encode, normalize, require

from . import DEFAULT
from .data import split


def init(assets):
    os.environ["USE_HUB_KERNELS"] = "NO"
    temp = TemporaryDirectory()
    offline_snapshot("gemma", resolve(assets, "gemma"), Path(temp.name))
    import mteb
    import torch

    from moeb.data import metadata

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(5363)
    require(torch.cuda.device_count() == 1, "Select one GPU with CUDA_VISIBLE_DEVICES")
    spec = MODELS["gemma"]
    mm = mteb.get_model_meta(spec["id"])
    require(mm.revision == spec["revision"], "Gemma revision changed")
    enc = mm.load_model(device="cuda:0", use_audio=False, use_image=True)
    enc.model.eval()
    require(not enc.model._can_flatten_inputs(), "Unexpected flattening")
    meta = metadata(STUDY, TASKS["flickr"])
    print("encoder ready", mm.revision, flush=True)
    return SimpleNamespace(enc=enc, temp=temp, meta=meta)


def text(model, strings, prompt, native=False):
    from datasets import Dataset

    data = SimpleNamespace(
        queries=Dataset.from_dict({"id": list(map(str, range(len(strings)))), "text": strings}),
        meta=model.meta,
    )
    values, tok = encode_queries(model.enc, data, MODELS["gemma"], prompt, 32, native=native)
    return normalize(values), tok


def vision(model, images):
    from datasets import Dataset, Features, Image, Value

    corpus = Dataset.from_dict(
        dict(image=[{"bytes": b, "path": None} for b in images], id=list(map(str, range(len(images))))),
        features=Features({"image": Image(), "id": Value("string")}),
    )
    return normalize(native_encode(model.enc, model.meta, corpus, "document", 8))


class Proposer:
    def __init__(self, qwen):
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        self.tok = AutoTokenizer.from_pretrained(qwen, local_files_only=True)
        self.lm = Qwen3_5ForConditionalGeneration.from_pretrained(
            qwen,
            local_files_only=True,
            device_map={"": "cuda:0"},
            dtype=torch.bfloat16,
            use_kernels=False,
            attn_implementation="sdpa",
        ).eval()
        self.usage = []
        print("Qwen3.5-4B ready", flush=True)

    def generate(self, msg):
        import torch

        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        with torch.inference_mode():
            result = self.lm.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=self.tok.eos_token_id,
            )
        tokens = result[0, inputs.input_ids.shape[1] :]
        self.usage.append([inputs.input_ids.shape[1], len(tokens)])
        return self.tok.decode(tokens, skip_special_tokens=True).strip()


class Scorer:
    def __init__(self, model, assets, mode, part):
        self.model = model
        self.part = part
        n = {"train": 1, "dev": 2, "held": 5}[part]
        groups, images = split(assets, mode, part)
        self.docs = np.vstack([vision(model, images[i : i + 128]) for i in range(0, 1024, 128)])
        require(self.docs.shape == (1024, 768) and np.isfinite(self.docs).all(), "Invalid gallery")
        self.tokens = {}
        self.cache = {}
        self.queries = [t for item in groups for t in item["captions"][:n]]
        self.refs = np.repeat(np.arange(len(groups)), n)

    def reset_queries(self):
        """Each original search worker started with a fresh query cache."""
        self.tokens.clear()
        self.cache.clear()

    def score(self, p):
        if p in self.cache:
            return self.cache[p]
        features, tokens = text(self.model, self.queries, p, native=p == DEFAULT)
        require(len(tokens) == len(self.queries), "Missing query inputs")
        for prev in self.tokens.values():
            require(
                all(a != b for a, b in zip(tokens, prev, strict=True)),
                "Duplicate model inputs across prompts",
            )
        self.tokens[p] = tokens
        sim = features.astype("float64") @ self.docs.astype("float64").T
        order = np.argsort(-sim, axis=1, kind="stable")
        ranks = (order == self.refs[:, None]).argmax(axis=1) + 1
        require(np.array_equal(order[np.arange(len(order)), ranks - 1], self.refs), "Missing target")
        scores = np.where(ranks <= 10, 1 / np.log2(1 + ranks), 0.0)
        gaps = sim[np.arange(len(order)), self.refs] - sim[np.arange(len(order)), order[:, 9]]
        self.cache[p] = dict(scores=scores, ranks=ranks, gap=gaps, top=order[:, :10].copy())
        print("eval", self.part, repr(p), float(scores.mean()), flush=True)
        return self.cache[p]

    def means(self, candidates):
        return {p: float(self.score(p)["scores"].mean()) for p in candidates}
