"""Measure the effect of task instructions on visual retrieval."""

import argparse
import subprocess
import sys
from pathlib import Path

from .config import DRAWS, FILES, MODELS, ROOT, STUDY, TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the matrix and download sizes")
    fetch = commands.add_parser("fetch", help="download and validate pinned assets")
    fetch.add_argument("keys", nargs="+", choices=[*FILES, "all"])
    fetch.add_argument("--assets", type=Path, default=Path("assets"))
    fetch.add_argument("--check-only", action="store_true")
    run = commands.add_parser("run", help="encode one model/task on a GPU")
    run.add_argument("model", choices=MODELS)
    run.add_argument("task", choices=TASKS)
    run.add_argument("--assets", type=Path, default=Path("assets"))
    run.add_argument("--full", action="store_true", help="use all queries and documents")
    run.add_argument("--output", type=Path, default=Path("runs"))
    matrix_parser = commands.add_parser("matrix", help="run or resume all 27 model/task pairs serially")
    matrix_parser.add_argument("--assets", type=Path, default=Path("assets"))
    matrix_parser.add_argument("--output", type=Path, default=Path("runs"))
    matrix_parser.add_argument("--full", action="store_true")
    commands.add_parser("verify", help="check the shipped evidence and aggregate files")
    for cmd in ("replay", "report"):
        p = commands.add_parser(
            cmd, help="summarize " + ("shipped evidence" if cmd == "replay" else "new runs")
        )
        if cmd == "report":
            p.add_argument("source", type=Path)
        p.add_argument("--output", type=Path, default=Path("runs") / cmd)
        p.add_argument("--draws", type=int, default=DRAWS)
    fig = commands.add_parser("figures", help="redraw the three study figures from a complete report")
    fig.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "list":
        for key, files in FILES.items():
            print(f"{key:8} {sum(x[0] for x in files.values()) / 1e9:6.2f} GB")
        print("Supported cells:", " ".join(STUDY["partitions"]))
    elif args.command == "fetch":
        from .assets import resolve

        for key in FILES if "all" in args.keys else args.keys:
            print("Checking", key, flush=True)
            resolve(args.assets, key, download=not args.check_only)
    elif args.command == "matrix":
        from .matrix import matrix

        matrix(args.assets, args.output, args.full)
    elif args.command == "run":
        from .inference import run

        run(
            args.model,
            args.task,
            args.assets,
            args.output / ("full" if args.full else "pilot"),
            not args.full,
        )
    elif args.command == "figures":
        if (ROOT / "reference").resolve() == args.folder.resolve():
            parser.error("Use a fresh output directory")
        import json

        metadata = args.folder / "report.json"
        if not metadata.is_file() or set(json.loads(metadata.read_text())["cells"]) != set(
            STUDY["partitions"]
        ):
            parser.error("Figures require a complete replay or a complete full report")
        status = json.loads(metadata.read_text())
        if status["stage"] == "pilot" or status["draws"] != DRAWS:
            parser.error("Study figures require the full split and 10,000 draws")
        for f in ("plot", "issue_figure", "comparison"):
            subprocess.run([sys.executable, "-m", "moeb." + f, str(args.folder)], check=True)
    elif args.command == "verify":
        from .report import verify

        verify()
    else:
        from .report import report, verify

        if args.command == "replay":
            verify()
        report(
            getattr(args, "source", ROOT / "evidence"),
            args.output,
            args.draws,
            replay=args.command == "replay",
        )


if __name__ == "__main__":
    main()
