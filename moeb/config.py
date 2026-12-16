"""Frozen model and task definitions."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDY = json.loads((ROOT / "config/study.json").read_text())
FILES = json.loads((ROOT / "config/files.json").read_text())
PROMPTS = yaml.safe_load((ROOT / "config/prompts.yaml").read_text())
NAMES = dict(
    flickr="Flickr30k",
    coco="MS COCO",
    mars="Mars-VL-Pairs",
    vatex="VATEX v2",
    msrvtt="MSR-VTT",
    msvd="MSVD",
)
TASKS = STUDY["tasks"]
MODELS = STUDY["models"]
TEXT = ("gemma", "qwen")
SEED = STUDY["sampling"]["seed"]
DRAWS = STUDY["sampling"]["bootstrap_replicates"]


def arms(model):
    if model == "clip":
        return ["D", "P1", "P2", "P3", "P4"]
    if model in ("nano", "small"):
        return ["D", "no_prefix", "matching", "both"]
    return ["D", *(["G"] if model == "qwen" else []), *(f"P{i}" for i in range(9))]


def instruction(model, task, arm):
    p = PROMPTS[TASKS[task]["id"]]
    if arm == "period":
        return p["P1"].removesuffix(".")
    return p["D_" + model if arm == "D" else arm]
