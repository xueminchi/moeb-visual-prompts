"""CPU-only replay checks, plus a synthetic search when GEPA is installed."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from moeb.prompt_search import DEFAULT, MODES, RELEASE, SEEDS
from moeb.prompt_search.results import choices, read, replay, summarize
from moeb.prompt_search.search import parse


def test_two_rounds(tmp_path):
    replay(tmp_path)
    for mode in MODES:
        lock, pools = choices(RELEASE / mode, mode)
        assert len(pools) == 3
        assert lock["arms"]["simple"] == DEFAULT
        for seed in SEEDS:
            assert lock["arms"][f"gepa{seed}"] == lock["arms"][f"internal{seed}"] == DEFAULT
    assert lock["arms"]["alternative5363"] == "source image"
    assert lock["arms"]["alternative15363"] == "search material"
    assert lock["arms"]["alternative_fixed"] == "image retrieval"
    report = read(RELEASE / "short/report.json")
    assert report["default"]["ndcg10"] == pytest.approx(0.90772)
    for name in ("alternative_fixed", "alternative5363", "alternative15363"):
        assert report[name]["vs_default"][2] < 0


def test_integrity():
    folder = RELEASE / "short"
    arms = read(folder / "freeze.json")["arms"]
    with (
        np.load(folder / "paired.npz", allow_pickle=False) as s,
        np.load(folder / "changed.npz", allow_pickle=False) as c,
    ):
        scores, changed = dict(s), dict(c)
    scores["simple"][0, 0] = 1 - int(scores["default"][0, 0] == 1)
    with pytest.raises(ValueError, match="Shared prompt mismatch"):
        summarize(arms, scores, changed)


def test_length_and_duplicates():
    assert parse("LABEL: Find the right image.", "short", []) is None
    assert parse("LABEL: Find the right image.", "pilot", []) == "Find the right image."
    assert parse("LABEL: Search Result.", "short", [DEFAULT]) is None
    assert parse("LABEL: search-image", "short", []) is None
    assert parse("Reason\nLABEL:  Source   IMAGE!", "short", []) == "source image"


@pytest.mark.parametrize("mode", MODES)
def test_search_with_synthetic_models(mode, monkeypatch, tmp_path):
    pytest.importorskip("gepa")
    from moeb.prompt_search import run

    class ProposalStream:
        def __init__(self, path):
            self.labels = iter(
                [
                    p
                    for seed in SEEDS
                    for p in read(RELEASE / mode / f"dev-gepa-{seed}.json")["pool"][1:]
                ]
            )

        def generate(self, question):
            assert "Training feedback" in question
            self.usage.append([1, 1])
            return "LABEL: " + next(self.labels)

    class Scores:
        def __init__(self, model, assets, variant, part):
            if part == "held":
                assert (tmp_path / variant / "freeze.json").is_file()
            self.queries = ["dummy"] * {"train": 1024, "dev": 2048, "held": 5120}[part]

        def reset_queries(self):
            pass

        def score(self, prompt):
            n = len(self.queries)
            ranks = np.full(n, 1 if prompt == DEFAULT else 2)
            return dict(
                ranks=ranks,
                scores=1 / np.log2(1 + ranks),
                gap=np.zeros(n),
                top=np.tile(np.arange(10), (n, 1)),
            )

        def means(self, candidates):
            return {p: float(self.score(p)["scores"].mean()) for p in candidates}

    monkeypatch.setattr(run, "init", lambda assets: None)
    monkeypatch.setattr(run, "prepare", lambda assets: None)
    monkeypatch.setattr(run, "Proposer", ProposalStream)
    monkeypatch.setattr(run, "Scorer", Scores)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda seed: None))
    run.run(tmp_path, mode, tmp_path)
    assert read(tmp_path / mode / "report.json")["default"]["ndcg10"] == 1.0
