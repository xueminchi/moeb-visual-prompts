"""Reconstruct the pinned MTEB test splits locally without decoding irrelevant columns."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .retrieval import require


@dataclass
class Split:
    meta: object
    queries: object
    corpus: object
    qids: list[str]
    docs: list[str]
    positives: list[list[str]]
    clusters: list[str]
    duplicates: list[bool]


def one_positive(qrels, qids, docs):
    gold = []
    allowed = set(docs)
    require(len(allowed) == len(docs) and len(set(qids)) == len(qids), "Duplicate IDs")
    require(set(qids) == set(qrels), "Mismatched qrels")
    for q in qids:
        rel = qrels[q]
        hits = [d for d, v in rel.items() if v == 1]
        require(
            len(hits) == 1 and set(rel.values()) <= {0, 1} and set(rel) <= allowed,
            "Expected one binary target per query",
        )
        gold.append(hits[0])
    return gold


def pilot_docs(gold, parent, sampling):
    rng = np.random.Generator(np.random.PCG64(sampling["seed"]))
    population = sorted({parent[d] for d in gold})
    n = sampling["pilot_clusters_per_task"]
    require(n <= len(population), "Insufficient independent pilot targets")
    chosen = set(rng.choice(population, n, replace=False))
    return {d for d in gold if parent[d] in chosen}


def metadata(plan, task):
    import mteb

    obj = mteb.get_task(task["id"])
    m = obj.metadata
    require(
        m.name == task["id"]
        and m.dataset["path"] == task["dataset"]
        and m.dataset["revision"] == task["revision"]
        and m.prompt["query"] == task["P1"],
        "task mismatch",
    )
    require(
        not obj.ignore_identical_ids and not obj.skip_first_result, "incompatible retrieval settings"
    )
    return m


def initial(base, video):
    if not video:
        q = pq.read_table(next((base / "query").glob("*.parquet")), columns=["id", "text"]).to_pydict()
        path = next((base / "corpus").glob("*.parquet"))
        ids = pq.read_table(path, columns=["id"])["id"].to_pylist()
        rel = {}
        for r in pq.read_table(next((base / "qrels").glob("*.parquet"))).to_pylist():
            require(r["query-id"] not in rel, "duplicate qrel")
            rel[r["query-id"]] = {r["corpus-id"]: r["score"]}
        return q["id"], q["text"], ids, one_positive(rel, q["id"], ids), {x: x for x in ids}, [path]
    files = sorted((base / "data").glob("*.parquet"))
    vs = [r for p in files for r in pq.read_table(p, columns=["caption", "video_id"]).to_pylist()]
    ids = [str(i) for i in range(len(vs))]
    parent = {
        k: re.fullmatch(r"(.+)_\d+_\d+", r["video_id"]).group(1) for k, r in zip(ids, vs, strict=True)
    }
    return ids, [r["caption"] for r in vs], ids, ids, parent, files


def rows(base, key):
    if key in ("flickr", "vatex"):
        qs, texts, ids, truth, parent, files = initial(base, key == "vatex")
        return qs, texts, ids, [[x] for x in truth], parent, files
    if key == "coco":
        q = pq.read_table(next(base.glob("query-*.parquet")), columns=["id", "text"]).to_pydict()
        path = next(base.glob("corpus-*.parquet"))
        ids = pq.read_table(path, columns=["id"])["id"].to_pylist()
        parent = {s: s for s in ids}

        def root(x):
            while parent[x] != x:
                x = parent[x]
            return x

        rel = {s: [] for s in q["id"]}
        for r in pq.read_table(next(base.glob("qrels-*.parquet"))).to_pylist():
            a, b = r["query-id"], r["corpus-id"]
            require(r["score"] == 1 and b in parent and b not in rel[a], "Bad COCO qrel")
            rel[a].append(b)
            u, w = root(rel[a][0]), root(b)
            parent[max(u, w)] = min(u, w)
        require(all(rel.values()), "missing positive")
        return q["id"], q["text"], ids, [rel[s] for s in q["id"]], {s: root(s) for s in ids}, [path]
    files = sorted((base / "data").glob("test-*.parquet"))
    if key == "mars":
        records = pq.read_table(files[0], columns=["key", "refined_caption"]).to_pydict()
        ids = list(map(str, records["key"]))
        texts = records["refined_caption"]
    else:
        texts = [s for f in files for s in pq.read_table(f, columns=["caption"])["caption"].to_pylist()]
        ids = list(map(str, range(len(texts))))
    return ids, texts, ids, [[s] for s in ids], {s: s for s in ids}, files


def split(plan, taskkey, pilot, base: Path, rank=0, count=1, decode=True):
    task = plan["tasks"][taskkey]
    video = task["modality"] == "text_to_video"
    qs, text, ds, truth, parent, files = rows(base, taskkey)
    gold = [g[0] for g in truth]
    require(
        len(set(qs)) == len(qs)
        and len(set(ds)) == len(ds)
        and all(isinstance(t, str) and t.strip() for t in text),
        "empty inputs or duplicates",
    )
    require(all(len({parent[x] for x in g}) == 1 for g in truth), "split component")
    require(
        (len(qs), len(ds)) == (task["n_queries"], task["n_documents"])
        and {d for g in truth for d in g} == set(ds),
        "split mismatch",
    )
    subset = pilot_docs(gold, parent, plan["sampling"]) if pilot else set(ds)

    def part(seq):
        return seq[len(seq) * rank // count : len(seq) * (rank + 1) // count]

    di = part([j for j, d in enumerate(ds) if d in subset])
    qi = part([j for j, d in enumerate(gold) if d in subset])
    selected = [ds[j] for j in di]
    qids = [qs[j] for j in qi]
    targets = [truth[j] for j in qi]
    freq = Counter(s for s, g in zip(text, gold, strict=True) if g in subset)
    q = c = meta = None
    if decode:
        from datasets import Dataset, Features, Image, Value, Video

        meta = metadata(plan, task)
        q = Dataset.from_dict({"id": qids, "text": [text[j] for j in qi]})
        column = "video" if video else "image"
        tables = []
        offset = 0
        for path in files:
            p = pq.ParquetFile(path)
            for k in range(p.num_row_groups):
                end = offset + p.metadata.row_group(k).num_rows
                keep = [j - offset for j in di if offset <= j < end]
                if keep:
                    tab = p.read_row_group(k, columns=[column]).replace_schema_metadata(None)
                    tables.append(tab.take(keep))
                offset = end
        require(offset == len(ds), "document count changed")
        table = pa.concat_tables(tables).append_column("id", pa.array(selected))
        features = Features({column: Video() if video else Image(), "id": Value("string")})
        from datasets import DatasetInfo

        c = Dataset(table, info=DatasetInfo(features=features))
    return Split(
        meta,
        q,
        c,
        qids,
        selected,
        targets,
        [parent[x[0]] for x in targets],
        [freq[text[j]] > 1 for j in qi],
    )
