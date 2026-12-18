import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

p = Path("full/au")


def table(k):
    return pq.read_table(next((p / k).glob("*.parquet"))).to_pylist()


q = table("query")
r = table("qrels")
by_id = {a["query-id"]: a["corpus-id"] for a in r}
idx = list(range(len(q)))


def root(i):
    while i != idx[i]:
        idx[i] = idx[idx[i]]
        i = idx[i]
    return i


keys = {}
texts = defaultdict(list)
for i, a in enumerate(q):
    t = a["text"]
    texts[t].append(i)
    for z in [("c", by_id[a["id"]]), ("t", t)]:
        idx[root(i)] = root(keys.setdefault(z, i))
x = np.array([root(i) for i in range(len(q))])
mask = np.array([len(texts[a["text"]]) == 1 for a in q])
print(len(q), len(texts), len(set(x)), np.bincount(x).max(), mask.sum())
np.savez_compressed(Path(os.environ["LOG"]) / "au_clusters.npz", cluster=x, unique=mask)
