"""Query-weighted cluster resampling on a fixed gallery."""

import numpy as np

from .retrieval import require


def validate_clusters(clusters):
    require(
        all(
            isinstance(x, str) and x.strip() and x.strip().lower() not in {"nan", "none", "null"}
            for x in clusters
        ),
        "Missing cluster ID",
    )


def cluster_ci(columns, clusters, nboot, seed, ratios=None):
    """Query-weighted percentile CIs with common bootstrap draws across estimates."""
    x = np.column_stack(list(columns.values())).astype(np.float64)
    require(x.shape[0] == len(clusters) and np.isfinite(x).all(), "Bad cluster table")
    validate_clusters(clusters)
    ids, inv = np.unique(clusters, return_inverse=True)
    require(len(ids) >= 2 and nboot >= 2, "At least two clusters and draws required")
    sums = np.zeros((len(ids), x.shape[1]))
    np.add.at(sums, inv, x)
    sizes = np.bincount(inv)
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty((nboot, x.shape[1]))
    for start in range(0, nboot, 128):
        n = min(nboot - start, 128)
        draws = rng.integers(0, len(ids), size=(n, len(ids)))
        counts = np.zeros((n, len(ids)), dtype=np.float64)
        np.add.at(counts, (np.arange(n)[:, None], draws), 1)
        boot[start : start + n] = (counts @ sums) / (counts @ sizes)[:, None]
    bounds = np.percentile(boot, [2.5, 97.5], axis=0)
    result = {
        key: {"mean": float(x[:, i].mean()), "ci95": bounds[:, i].tolist()}
        for i, key in enumerate(columns)
    }
    for label, (num, den) in (ratios or {}).items():
        num_draw = boot[:, list(columns).index(num)]
        den_draw = boot[:, list(columns).index(den)]
        valid = den_draw > 0
        d = result[den]["mean"]
        result[label] = {
            "mean": result[num]["mean"] / d if d else None,
            "ci95": np.percentile(num_draw / den_draw, [2.5, 97.5]).tolist() if valid.all() else None,
            "valid_draws": int(valid.sum()),
        }
    return result
