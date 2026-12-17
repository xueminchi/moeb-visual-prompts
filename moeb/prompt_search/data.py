"""Recover the exact four image groups without redistributing NoCaps examples."""

import json

import numpy as np

from moeb.assets import check, resolve
from moeb.retrieval import digest, require

from . import RELEASE

QWEN_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
NOCAPS = json.loads((RELEASE / "nocaps.json").read_text())


def prepare(assets, download=False):
    """Run downloads separately from the offline encoder process."""
    resolve(assets, "gemma", download=download)
    sources = (
        (
            "nocaps",
            NOCAPS["repo"],
            "dataset",
            NOCAPS["revision"],
            {k: (v["size"], v["sha256"]) for k, v in NOCAPS["files"].items()},
        ),
        (
            "qwen35",
            "Qwen/Qwen3.5-4B",
            "model",
            QWEN_REVISION,
            json.loads((RELEASE / "qwen.json").read_text()),
        ),
    )
    for key, repo, kind, revision, manifest in sources:
        folder = assets / key
        for rel, (size, sha) in manifest.items():
            if download and not (folder / rel).is_file():
                from huggingface_hub import hf_hub_download

                hf_hub_download(repo, filename=rel, repo_type=kind, revision=revision, local_dir=folder)
            check(folder / rel, size, sha)


def indices():
    with np.load(RELEASE / "indices.npz", allow_pickle=False) as f:
        require(set(f.files) == {"search", "dev", "pilot", "short"}, "Missing split")
        parts = dict(f)
    for a in parts.values():
        require(a.shape == (1024, 6) and a.dtype == np.uint16, "Bad index array")
        require((a[:, 0] < 4500).all() and (a[:, 1:] < 10).all(), "Invalid row or caption")
        require((np.diff(np.sort(a[:, 1:], axis=1), axis=1) > 0).all(), "Repeated caption index")
    require(len(np.unique(np.vstack(list(parts.values()))[:, 0])) == 4096, "Repeated image row")
    return parts


def split(assets, mode, part):
    """Read one split and verify the digest of its original ordered group manifest."""
    import pyarrow.parquet as pq

    chosen = indices()[{"train": "search", "dev": "dev", "held": mode}[part]]
    expected = json.loads((RELEASE / mode / "ready.json").read_text())
    require(expected["source"] == NOCAPS["revision"], "Dataset revision changed")
    rows = {int(row[0]): row[1:] for row in chosen}
    groups, images = {}, {}
    idx = 0
    for filename in sorted(NOCAPS["files"]):
        parquet = pq.ParquetFile(assets / "nocaps" / filename)
        for batch in parquet.iter_batches(60, columns=["image_open_images_id", "answer", "media"]):
            for row in batch.to_pylist():
                if idx in rows:
                    data = row["media"][0]["bytes"]
                    images[idx] = data
                    groups[idx] = dict(
                        uid=row["image_open_images_id"],
                        idx=idx,
                        sha=digest(data),
                        captions=[" ".join(row["answer"][int(i)].split()) for i in rows[idx]],
                    )
                idx += 1
    require(idx == 4500, "Unexpected NoCaps size")
    ordered = [groups[i] for i in rows]
    require(
        digest(json.dumps(ordered, sort_keys=True).encode()) == expected["groups"][part],
        f"{mode}/{part} group hash mismatch",
    )
    return ordered, [images[i] for i in rows]
