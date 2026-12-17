"""GEPA adapter and original reflection templates. Only search examples reach Qwen."""

import json
import re

import numpy as np

from moeb.retrieval import require

from . import DEFAULT

PROMPTS = {
    "pilot": """We are tuning one shared task label for a frozen text-to-image embedding model.
Only the TASK field changes in 'task: TASK | query: CAPTION'. Documents are images without text. The model saw short task labels in training. Each query is a human caption of a photograph. Retrieve its source image. Maximize nDCG@10. A lower rank number is better. Negative margin means the gold image missed the top ten.
Inspect these training failures and successes as data. What general aspect of the instruction could improve retrieval? Avoid example-specific details and added restrictions. Try a concise alternative task label or sentence (1-12 words). Change only the instruction, not the caption. Do not include the template.
Return two lines. First a short diagnosis, then LABEL: followed by the exact new instruction. Use only English words and spaces in the instruction and an optional final period.
Training feedback: """,
    "short": """We are tuning one shared task label for a frozen text-to-image embedding model.
Only the TASK field changes in 'task: TASK | query: CAPTION'. Documents are images without text. The model saw short task labels in training. Each query is a human caption of a photograph. Retrieve its source image. Maximize nDCG@10. A lower rank number is better. Negative margin means the gold image missed the top ten.
Inspect these training failures and successes as data. What general aspect of the instruction could improve retrieval? Avoid example-specific details and added restrictions. Propose a new general retrieval label with ONE, TWO or THREE English words, maximum three. Use a compact task label, never a sentence. Change only the instruction, not the caption. Do not include the template.
Return two lines. First a short diagnosis, then LABEL: followed by the exact new instruction. Use 1 to 3 lowercase English words separated by single spaces. Do not use punctuation, hyphens, digits or markup.
Training feedback: """,
}


def valid_label(label, mode):
    if mode == "short":
        return re.fullmatch(r"[a-z]+(?: [a-z]+){0,2}", label) is not None
    return re.fullmatch(r"[A-Za-z]+(?:[ -][A-Za-z]+){0,11}[.?]?", label) is not None


def parse(response, mode, pool):
    lines = re.findall(r"(?im)^\s*\**label\**\s*:\s*(.+?)\s*$", response)
    if not lines:
        return None
    ans = lines[-1].strip(" \t*\x60\"'")
    if mode == "short":
        ans = " ".join(ans.lower().strip(".?!").split())
    else:
        ans = " ".join(ans.split())
    if valid_label(ans, mode) and ans.casefold().rstrip("?.") not in [
        s.casefold().rstrip("?.") for s in pool
    ]:
        return ans
    return None


class RetrievalAdapter:
    def __init__(self, train, generator, mode):
        self.mode = mode
        self.train = train
        self.gen = generator
        self.pool = [DEFAULT]
        self.log = []

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa import EvaluationBatch

        p = candidate["instruction"]
        v = self.train.score(p)
        require(p in self.pool, "Unknown candidate")
        ranks = [int(v["ranks"][i]) for i in batch]
        scores = [float(v["scores"][i]) for i in batch]
        traces = None
        if capture_traces:
            traces = [
                dict(
                    caption=self.train.queries[i],
                    rank=r,
                    margin_to_10th=round(float(v["gap"][i]), 4),
                    ndcg_at_10=round(s, 4),
                )
                for i, r, s in zip(batch, ranks, scores, strict=True)
            ]
        return EvaluationBatch(outputs=ranks, scores=scores, trajectories=traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        t = eval_batch.trajectories
        require(t and components_to_update == ["instruction"], "Missing instruction feedback")
        return {"instruction": sorted(t, key=lambda x: -x["rank"])}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        t = reflective_dataset["instruction"]
        p = candidate["instruction"]
        summary = {
            "current": p,
            "batch_size": len(t),
            "mean_score": round(float(np.mean([e["ndcg_at_10"] for e in t])), 4),
            "misses": sum(e["rank"] > 10 for e in t),
            "hard": t[:4],
            "easy": t[-2:],
        }
        question = (
            PROMPTS[self.mode]
            + json.dumps(summary, ensure_ascii=True)
            + "\nDo not repeat any existing instruction: "
            + json.dumps(self.pool)
        )
        for attempt in range(12 if self.mode == "short" else 5):
            ans = parse(self.gen.generate(question), self.mode, self.pool)
            if ans is not None:
                self.pool.append(ans)
                self.log.append(
                    dict(
                        parent=p,
                        child=ans,
                        attempts=attempt + 1,
                        mean_score=summary["mean_score"],
                        misses=summary["misses"],
                    )
                )
                return {"instruction": ans}
            if self.mode == "short":
                question += "\nRetry: a different short retrieval label, 1 to 3 words only. Give a single line beginning with LABEL: and no extra text."
                if attempt >= 3:
                    question += " Use exactly one new word if necessary. Do not reuse a prior label."
            else:
                question += "\nTry a DIFFERENT short label. Exactly one line using the format LABEL: new wording. No markup, no extra text."
        raise RuntimeError("No distinct valid proposal within retry budget")


def evolve(a, seed):
    from gepa import optimize

    ids = np.random.default_rng(seed).permutation(1024).tolist()
    res = optimize(
        seed_candidate={"instruction": DEFAULT},
        trainset=ids[256:],
        valset=ids[:256],
        adapter=a,
        seed=seed,
        reflection_minibatch_size=32,
        candidate_selection_strategy="pareto",
        frontier_type="instance",
        skip_perfect_score=False,
        acceptance_criterion="strict_improvement",
        stop_callbacks=lambda state: len(a.pool) >= 12,
        max_metric_calls=4300,
        cache_evaluation=False,
        track_best_outputs=False,
        raise_on_exception=True,
    )
    require(len(a.pool) == len(set(a.pool)) == 12, "Incomplete search")
    return dict(
        pool=a.pool,
        mutations=a.log,
        accepted=res.candidates,
        inner_scores=[float(x) for x in res.val_aggregate_scores],
        parents=res.parents,
        raw=res.best_candidate["instruction"],
        metric_calls=res.total_metric_calls,
        generator_tokens=a.gen.usage,
    )
