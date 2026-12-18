"""Exploratory familywise sensitivity. Use 100,000 cluster draws to estimate the tails."""

import numpy as np
from analyze import read, save, tasks


def simultaneous():
    rows = []
    keys = ["P1", "P2", "P3", "P4"]
    family = len(tasks) * len(keys)
    draws = 100000
    for k in tasks:
        v, d, x, get, r = read("gemma", k)
        a = np.column_stack([get(t) - get("D") for t in keys])
        _, idx = np.unique(x["cluster"], return_inverse=True)
        idx = idx.ravel()
        size = np.bincount(idx)
        m = len(size)
        sums = np.zeros((m, 4))
        np.add.at(sums, idx, a)
        rng = np.random.default_rng(5363)
        out = np.empty((draws, 4))
        for start in range(0, draws, 128):
            n = min(128, draws - start)
            sample = rng.integers(0, m, (n, m))
            hist = np.bincount((sample + m * np.arange(n)[:, None]).ravel(), minlength=m * n).reshape(
                n, m
            )
            out[start : start + n] = hist @ sums / (hist @ size)[:, None]
        lo, hi = np.quantile(out, [0.025 / family, 1 - 0.025 / family], axis=0)
        for t, mn, lower, upper in zip(keys, a.mean(0), lo, hi, strict=True):
            rows.append(dict(task=tasks[k], contrast=t + "-D", delta=mn, bonf_lo=lower, bonf_hi=upper))
        print(k, round(hi.max() * 100, 3), sum(hi < 0), flush=True)
    save("familywise", rows)


if __name__ == "__main__":
    simultaneous()
