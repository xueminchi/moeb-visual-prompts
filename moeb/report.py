"""Validate input provenance, reduce each cell and compare published numerical fields."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .align import export
from .analysis import controls, prefix, text_model
from .config import DRAWS, PROMPTS, ROOT, SEED, STUDY, TASKS, TEXT, arms
from .retrieval import digest, require

IDENTIFIERS = ("model", "task", "condition", "sample", "metric", "k", "quartile", "quintile")


def verify():
    manifest = json.loads((ROOT / "checksums.json").read_text())
    for rel, h in manifest.items():
        require(digest((ROOT / rel).read_bytes()) == h, f"File changed: {rel}")
    require(
        {p.stem for p in (ROOT / "evidence").glob("*.npz")} == set(STUDY["partitions"]),
        "Evidence coverage changed",
    )
    print(f"Checked {len(manifest)} files including {len(STUDY['partitions'])} model-task pairs")


def keyed(p):
    with p.open(newline="") as f:
        data = {}
        for row in csv.DictReader(f):
            key = tuple(row.get(k) for k in IDENTIFIERS)
            require(key not in data, f"Duplicate {key} in {p.name}")
            data[key] = row
    return data


def compare(folder, tol=1e-7):
    """Strict coverage and schema checks. Compare numeric fields by absolute error."""
    count = 0
    for table in sorted((ROOT / "reference").glob("*.csv")):
        expected = keyed(table)
        found = keyed(folder / table.name)
        require(found.keys() == expected.keys(), f"Row mismatch in {table.name}")
        for key, a in expected.items():
            b = found[key]
            require(a.keys() == b.keys(), f"Column mismatch in {table.name}")
            for col, v in a.items():
                if b[col] == v:
                    continue
                try:
                    ok = math.isclose(float(v), float(b[col]), rel_tol=0, abs_tol=tol)
                except ValueError:
                    ok = False
                require(ok, f"{table.name} {key} {col}: {b[col]} vs {v}")
        count += len(found)
        print(f"{table.name} matched ({len(found)} rows)")
    print(f"Matched {count} rows at absolute tolerance {tol:g}")


def load(path, cell, replay):
    model, key = cell.split("-")
    if replay:
        gallery = TASKS[key]["n_documents"]
        n = TASKS[key]["n_queries"]
        stage = "replay"
    else:
        meta = json.loads(path.with_suffix(".json").read_text())
        require(
            meta["cell"] == cell and meta["sha256"] == digest(path.read_bytes()),
            "Cell or data mismatch",
        )
        require(
            meta["config"]
            == {p.name: digest(p.read_bytes()) for p in (ROOT / "config").glob("*") if p.is_file()},
            "Configuration changed",
        )
        stage = meta["stage"]
        n = meta["queries"]
        gallery = meta["gallery"]
        if stage == "full":
            require(
                (n, gallery) == (TASKS[key]["n_queries"], TASKS[key]["n_documents"]),
                "Invalid task size",
            )
    with np.load(path, allow_pickle=False) as data:
        z = dict(data)
    require(
        all(a.shape == (n,) and a.dtype.kind in "ibuf" and np.isfinite(a).all() for a in z.values()),
        "Invalid evidence",
    )
    for c in arms(model):
        require(np.all((z[c + "_score"] >= 0) & (z[c + "_score"] <= 1 + 1e-12)), "Invalid nDCG")
        require(np.all((z[c + "_loss"] >= 0) & (z[c + "_loss"] <= 10)), "Invalid replacement count")
    return stage, gallery, z


def report(folder: Path, out: Path, draws, replay=False):
    require(draws >= 2, "Use at least two bootstrap draws")
    require(
        out.resolve() not in [folder.resolve(), ROOT / "reference", ROOT / "evidence", ROOT / "config"],
        "Choose a separate report directory",
    )
    paths = {p.stem: p for p in folder.glob("*.npz")}
    require(
        paths and set(paths) <= set(STUDY["partitions"]),
        "Expected model-task NPZ files in a single stage",
    )
    out.mkdir(exist_ok=True, parents=True)
    existing = out / "report.json"
    if existing.exists():
        last = json.loads(existing.read_text())
        require(last["cells"] == sorted(paths), "Different set of cells. Choose a new report folder.")
    tables = defaultdict(list)
    stages = set()
    for key in TASKS:
        joint = {}
        for m in ("clip", *TEXT, "nano", "small"):
            cell = m + "-" + key
            if cell not in paths:
                continue
            stage, gallery, z = load(paths[cell], cell, replay)
            stages.add(stage)
            require(len(stages) == 1, "Never mix pilots with full runs")
            if m in TEXT:
                text_model(m, key, z, tables, draws, gallery)
            else:
                controls(m, key, z, tables)
            if "prefix_score" in z:
                joint[m] = z
        if joint:
            prefix(key, joint, tables, draws)
    for model in TEXT:
        selected = [x for x in tables.get("task_answers", []) if x["model"] == model]
        if len(selected) == len(TASKS):
            for j, row in enumerate(sorted(selected, key=lambda x: -x["shift"]), 1):
                row["rank_by_shift"] = j
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    if "conditions" in tables:
        export(out, PROMPTS)
    status = dict(stage=stages.pop(), seed=SEED, draws=draws, cells=sorted(paths))
    (out / "report.json").write_text(json.dumps(status, indent=2) + "\n")
    print(f"Report for {len(paths)} cells written to {out}")
    if replay and draws == DRAWS:
        compare(out)
