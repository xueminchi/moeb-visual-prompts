"""Resolve only the pinned files. The standard HF download cache is never relabelled."""

import hashlib
import os
from pathlib import Path

from .config import FILES, MODELS, TASKS
from .retrieval import require


def check(file, size, expected):
    require(file.stat().st_size == size, f"Size mismatch for {file}")
    h = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(b"blob %d\0" % size)
    with file.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    require(h.hexdigest() == expected, f"Checksum mismatch for {file}")


def resolve(root, key, download=False):
    spec = MODELS[key] if key in MODELS else TASKS[key]
    folder = root / key
    for rel, (size, sha) in FILES[key].items():
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts, "Invalid manifest")
        dest = folder / rel
        if not dest.is_file():
            if not download:
                raise FileNotFoundError(f"Missing {dest}. Run the fetch command first.")
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=spec.get("id") if key in MODELS else spec["dataset"],
                repo_type="model" if key in MODELS else "dataset",
                filename=rel,
                revision=spec["revision"],
                local_dir=folder,
            )
        check(dest, size, sha)
    return folder.resolve()


def offline_snapshot(model, source, cache):
    """The pinned Jina loader also reads main. Confine it to a temporary cache."""
    spec = MODELS[model]
    os.environ.update(
        HF_HUB_CACHE=str(cache),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_MODULES_CACHE=str(cache / "modules"),
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    base = cache / ("models--" + spec["id"].replace("/", "--"))
    (base / "refs").mkdir(parents=True)
    snap = base / "snapshots" / spec["revision"]
    snap.mkdir(parents=True)
    for rel in FILES[model]:
        target = snap / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((source / rel).resolve())
    (base / "refs/main").write_text(spec["revision"])
