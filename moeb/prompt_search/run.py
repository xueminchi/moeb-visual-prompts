"""Single-GPU version of the original multi-worker search and evaluation."""

import random
import shutil

import numpy as np

from moeb.retrieval import require

from . import DEFAULT, FIXED, RELEASE, SEEDS
from .data import prepare
from .encoder import Proposer, Scorer, init
from .results import choices, read, save_tables, summarize, tables, write
from .search import RetrievalAdapter, evolve


def evaluate(scorer, arms, folder):
    # Different selectors can pick the same prompt. Score that prompt only once.
    unique = {p: scorer.score(p) for p in dict.fromkeys(arms.values())}
    scores = {name: unique[p]["scores"].reshape(1024, 5) for name, p in arms.items()}
    top = {p: np.sort(row["top"], axis=1) for p, row in unique.items()}
    changed = {name: (top[p] != top[DEFAULT]).any(axis=1).reshape(1024, 5) for name, p in arms.items()}
    report = summarize(arms, scores, changed)
    np.savez_compressed(folder / "paired.npz", **scores)
    np.savez_compressed(folder / "changed.npz", **changed)
    write(folder / "report.json", report)
    return report


def run(assets, mode, out):
    folder = out / mode
    require(not folder.resolve().is_relative_to(RELEASE.resolve()), "Use a separate output directory")
    # The inference process stays offline. Set the temporary HF cache before torch or MTEB imports.
    prepare(assets)
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(RELEASE / mode / "ready.json", folder / "ready.json")
    model = init(assets)
    import torch

    train = Scorer(model, assets, mode, "train")
    dev = Scorer(model, assets, mode, "dev")
    for part, scorer in (("train", train), ("dev", dev)):
        scores = scorer.means(FIXED[mode])
        write(folder / f"{part}-fixed.json", dict(scores=scores, winner=max(scores, key=scores.get)))
    gen = Proposer(assets / "qwen35")
    for seed in SEEDS:
        train.reset_queries()
        dev.reset_queries()
        gen.usage = []
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        result = evolve(RetrievalAdapter(train, gen, mode), seed)
        result["seed"] = seed
        result["train_means"] = train.means(result["pool"])
        dv = result["dev_means"] = dev.means(result["pool"])
        result["chosen"] = max(dv, key=dv.get)
        write(folder / f"dev-gepa-{seed}.json", result)
    del train, dev, gen, scorer
    spec, pools = choices(folder, mode)
    write(folder / "freeze.json", spec)
    require(read(folder / "freeze.json") == spec, "Could not lock choices")
    held = Scorer(model, assets, mode, "held")
    report = evaluate(held, spec["arms"], folder)
    save_tables(folder, *tables(mode, pools, report))
    print("Results in", folder)
