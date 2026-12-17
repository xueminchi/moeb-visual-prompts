"""Replay the two NoCaps studies or launch a new search."""

import argparse
from pathlib import Path

from moeb.report import verify

from . import MODES
from .data import prepare
from .results import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cpu = commands.add_parser("replay", help="verify and reproduce both result tables offline")
    cpu.add_argument("--output", type=Path, default=Path("runs/replay/gepa"))
    fetch = commands.add_parser("fetch", help="fetch pinned model and dataset files")
    fetch.add_argument("--check-only", action="store_true")
    gpu = commands.add_parser("run", help="search and score one round on a single GPU")
    gpu.add_argument("mode", choices=MODES)
    gpu.add_argument("--output", type=Path, default=Path("runs/gepa"))
    for p in (fetch, gpu):
        p.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()
    verify()
    if args.command == "replay":
        replay(args.output)
    elif args.command == "fetch":
        prepare(args.assets, download=not args.check_only)
    else:
        from .run import run

        run(args.assets, args.mode, args.output)


if __name__ == "__main__":
    main()
