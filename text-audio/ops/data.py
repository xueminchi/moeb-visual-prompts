import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load(key):
    import mteb
    from datasets import Audio, Dataset

    name, *instructions = json.load(open("prompts.json"))[key]
    task = mteb.get_task(name)
    meta = task.metadata
    assert meta.dataset["revision"] == json.load(open(f"snapshots/{key}.json"))["sha"]
    base = Path("full") / key
    audio = key in ("mac", "au", "clo")

    def files(pattern):
        files = sorted(base.glob(pattern))
        assert files and all(Path(str(p) + ".ok").is_file() for p in files), pattern
        if pattern.startswith("corpus/"):
            assert len(files) == (5 if key == "clo" else 1)
        return files

    def rows(pattern):
        return [json.loads(s) for p in files(pattern) for s in p.open()]

    def pq(pattern):
        import pyarrow.parquet as arrow

        return arrow.read_table([str(p) for p in files(pattern)]).to_pylist()

    if audio:
        assert not (meta.prompt or {}).get("query")
        q = pq(("query/" if key == "mac" else "queries/") + "test-*.parquet")
        r = pq("qrels/test-*.parquet")
        c = Dataset.from_parquet(
            [str(p) for p in files("corpus/" + ("corpus" if key == "mac" else "test") + "-*.parquet")]
        ).select_columns(["id", "audio"])
        if not isinstance(c.features["audio"], Audio):
            c = c.cast_column("audio", Audio())
    else:
        assert meta.prompt["query"] == instructions[0], meta.prompt
        q = rows("queries.jsonl")
        r = rows("qrels/test.jsonl")
        cr = rows("corpus.jsonl")
        c = Dataset.from_dict(
            dict(
                id=[str(x["_id"]) for x in cr],
                text=[x["text"] for x in cr],
                title=[x.get("title") or "" for x in cr],
            )
        )
    docs = list(map(str, c["id"]))
    assert len(docs) == len(set(docs))
    qrels = {}
    for x in r:
        d = qrels.setdefault(str(x["query-id"]), {})
        i = str(x["corpus-id"])
        assert i not in d or d[i] == int(x["score"])
        d[i] = int(x["score"])
    ids = []
    texts = []
    for x in q:
        i = str(x["id" if audio else "_id"])
        if i in qrels:
            ids.append(i)
            texts.append(x["text"])
    assert len(set(ids)) == len(ids) and set(ids) == set(qrels) and all(texts)
    dd = set(docs)
    missing = set().union(*(set(x) for x in qrels.values())) - dd
    reachable = np.array(
        [
            any(
                v > 0 and did in dd and not (task.ignore_identical_ids and qid == did)
                for did, v in qrels[qid].items()
            )
            for qid in ids
        ]
    )
    print("missing labels", len(missing), "unreachable", int((~reachable).sum()), flush=True)
    assert (not missing and reachable.all()) or key == "arg"
    if key == "arg":
        assert all(len(r) == 1 for r in qrels.values())
    assert all(max(x.values()) > 0 for x in qrels.values())
    queries = Dataset.from_dict({"id": ids, "text": texts})
    print(
        name,
        len(ids),
        len(docs),
        "labels",
        dict(Counter(int(x["score"]) for x in r)),
        "same IDs",
        len(set(ids) & set(docs)),
        task.ignore_identical_ids,
        flush=True,
    )
    return SimpleNamespace(
        meta=meta,
        queries=queries,
        qids=ids,
        corpus=c,
        docs=docs,
        reachable=reachable,
        qrels=qrels,
        audio=audio,
        ignore=task.ignore_identical_ids,
        inst=instructions,
    )


if __name__ == "__main__":
    import sys
    import traceback

    for key in sys.argv[1:]:
        try:
            a = load(key)
            if a.audio:
                print(a.corpus[0]["audio"].get_all_samples().data.shape)
        except Exception:
            traceback.print_exc()
