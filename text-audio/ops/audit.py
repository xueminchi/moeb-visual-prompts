import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from data import load

p = Path("full/au")


def rows(n):
    return pq.read_table(list((p / n).glob("*.parquet"))[0], columns=["id", "text"]).to_pylist()


a, b = rows("query"), rows("queries")
audit = {
    "audio_query": dict(
        n_query=len(a),
        n_queries=len(b),
        same_order=a == b,
        same_pairs=dict((r["id"], r["text"]) for r in a) == dict((r["id"], r["text"]) for r in b),
    )
}
print(audit, flush=True)
for k in ["sci", "nf", "arg", "mac", "au", "clo"]:
    d = load(k)
    tx = list(d.queries["text"])
    audit[k] = dict(
        doc_n=len(d.docs),
        n=len(tx),
        distinct=len(set(tx)),
        missing=int(sum(~d.reachable)),
        multigold=sum(len(r) > 1 for r in d.qrels.values()),
        max_q_chars=max(map(len, tx)),
        n_empty=sum(not s.strip() for s in tx),
        n_doc_no_hit=len(set(d.docs) - set().union(*(set(r) for r in d.qrels.values()))),
    )
    print(k, audit[k], flush=True)
Path(os.environ["LOG"], "audit.json").write_text(json.dumps(audit, indent=2))
