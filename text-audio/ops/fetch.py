import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def need(k, p):
    if k == "clap":
        return p.endswith((".bin", ".json", "merges.txt"))
    if k in ["sci", "nf", "arg"]:
        return p in ["corpus.jsonl", "queries.jsonl", "qrels/test.jsonl"]
    return p.endswith(".parquet") or p == "README.md"


def job(a):
    k, repo, rev, r = a
    p = r["rfilename"]
    size = r["size"]
    dest = Path("full") / k / p
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists() and dest.stat().st_size == size and Path(str(dest) + ".ok").exists():
        return True
    url = (
        "https://huggingface.co/"
        + ("" if k in ["clap"] else "datasets/")
        + repo
        + "/resolve/"
        + rev
        + "/"
        + p
    )
    tmp = Path(str(dest) + ".part")
    for trial in range(4):
        rc = subprocess.run(
            [
                "curl",
                "--connect-timeout",
                "12",
                "--max-time",
                "650",
                "--speed-limit",
                "15000",
                "--speed-time",
                "45",
                "-fsSL",
                "--max-filesize",
                str(max(size, 16384)),
                "-o",
                str(tmp),
                url + "?download=1&attempt=" + str(trial),
            ],
            stderr=subprocess.PIPE,
        )
        if rc.returncode == 0 and tmp.stat().st_size == size:
            with tmp.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            if "lfs" in r:
                assert sha == r["lfs"]["sha256"]
            else:
                assert (
                    hashlib.sha1(b"blob " + str(size).encode() + b"\0" + tmp.read_bytes()).hexdigest()
                    == r["blobId"]
                )
            tmp.replace(dest)
            Path(str(dest) + ".ok").write_text(sha)
            print("verified", k, p, size, flush=True)
            return True
        print("retry", k, p, rc.returncode, rc.stderr.decode(errors="replace")[:140], flush=True)
        time.sleep(3 + 2 * trial)
    print("failed", k, p, flush=True)
    return False


run = []
for k in sys.argv[1:]:
    s = json.loads(Path(f"snapshots/{k}.json").read_bytes())
    run.extend(
        (k, s["id"], s["sha"], r)
        for r in sorted(s["siblings"], key=lambda x: -x["size"])
        if need(k, r["rfilename"])
    )
with cf.ThreadPoolExecutor(int(os.getenv("N", "6"))) as pool:
    ok = list(pool.map(job, run))
    print(len(ok), sum(ok), flush=True)
    assert all(ok)
