import concurrent.futures as ft
import json
import subprocess
from pathlib import Path

spec = dict(
    sci=("mteb/scifact", "d56462d0e63a25450459c4f213e49ffdb866f7f9"),
    nf=("mteb/nfcorpus", "ec0fa4fe99da2ff19ca1214b7966684033a58814"),
    arg=("mteb/arguana", "c22ab2a51041ffd869aaddef7af8d8215647e41a"),
    mac=("mteb/MACS_t2a", "8fc9588704d45687b0f36fd5baf772ce03ec93ac"),
    clo=("mteb/clotho_t2a_v2", "b2cd4afaed3837d95fdcded92822171940b21fe3"),
    au=("mteb/audiocaps_t2a", "cb63d82bd4b2868f5e6410bf771d1c91bfc50203"),
    clap=("laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"),
)


def one(k):
    repo, sha = spec[k]
    url = (
        "https://huggingface.co/api/"
        + ("models" if k == "clap" else "datasets")
        + "/"
        + repo
        + "/revision/"
        + sha
        + "?blobs=true"
    )
    d = json.loads(subprocess.check_output(["curl", "-fsSL", "--max-time", "35", "--retry", "3", url]))
    assert d["sha"] == sha
    print(
        k,
        d.get("gated"),
        [(f["rfilename"], round(f["size"] / 1e6, 2)) for f in d["siblings"]][:25],
        flush=True,
    )
    Path("snapshots", k + ".json").write_text(json.dumps({f: d[f] for f in ["id", "sha", "siblings"]}))


with ft.ThreadPoolExecutor(7) as pool:
    list(pool.map(one, spec))
