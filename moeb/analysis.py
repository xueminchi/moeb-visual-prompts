"""All estimators operate on derived query-level statistics, shared by replay and new runs."""

import numpy as np

from .bootstrap import cluster_ci
from .config import MODELS, NAMES, SEED, TASKS, arms, instruction
from .retrieval import require


def intervals(ci, names):
    return {
        name + suffix: value
        for name, source in names.items()
        for suffix, value in zip(
            ("", "_lo", "_hi"), (ci[source]["mean"], *ci[source]["ci95"]), strict=True
        )
    }


def fraction(mask, values):
    return float(values[mask].mean()) if mask.any() else None


def jaccard(loss, k=10):
    return (k - loss) / (k + loss)


def controls(model, key, z, rows):
    clip = model == "clip"
    for c in arms(model):
        score = z[c + "_score"].mean()
        rows["controls"].append(
            dict(
                round=1 if key in ("flickr", "vatex") else 2,
                dataset=NAMES[key],
                modality=TASKS[key]["modality"].split("_")[-1],
                task=TASKS[key]["id"],
                model=MODELS[model]["id"],
                condition=c,
                ndcg_at_10=score,
                shift_reference="D",
                mean_cosine_distance=z[c + "_vs_D"].mean(),
                rank_reference="P1" if clip else "D",
                jaccard_at_10=jaccard(z[c + "_loss"]).mean(),
                delta_vs_D=score - z["D_score"].mean(),
                ndcg_range_P1_P4=0 if clip else None,
                mean_cosine_distance_vs_P0=None,
                delta_vs_P0=None,
                mean_cosine_distance_vs_P1=None,
                delta_vs_P1=None,
            )
        )


def text_model(model, key, z, rows, draws, gallery):
    cl = list(map(str, z["cluster"]))
    n = len(cl)
    info = dict(model=model, task=key, dataset=NAMES[key], n=n)
    scores = {a: z[a + "_score"].mean() for a in arms(model)}
    p1 = z["P1_score"]
    gain = p1 - z["P0_score"]
    shift = z["P1_vs_P0"]
    spread4 = np.ptp([scores[f"P{i}"] for i in range(1, 5)])
    spread8 = np.ptp([scores[f"P{i}"] for i in range(1, 9)])
    for c, value in scores.items():
        lost = z[c + "_loss"]
        delta = z[c + "_score"] - p1
        rows["conditions"].append(
            dict(
                **info,
                task_id=TASKS[key]["id"],
                model_id=MODELS[model]["id"],
                condition=c,
                prompt=instruction(model, key, c),
                ndcg_at_10=value,
                delta_vs_P0=value - scores["P0"],
                delta_vs_D=value - scores["D"],
                delta_vs_P1=delta.mean(),
                abs_delta_vs_P1=np.abs(delta).mean(),
                shift_vs_P0=z[c + "_vs_P0"].mean(),
                shift_vs_P1=z[c + "_vs_P1"].mean(),
                shift_vs_D=z[c + "_vs_D"].mean(),
                jaccard_vs_P1=jaccard(lost).mean(),
                top10_changed=(lost > 0).mean(),
                top1_changed=z[c + "_top1"].mean(),
                mean_replaced=lost.mean(),
                ndcg_range_P1_P4=spread4,
                ndcg_range_P1_P8=spread8,
            )
        )
    loss = z["P2_loss"]
    change = loss > 0
    top = z["P2_top1"]
    fixed = z["fixed"]
    for k, d in [(1, top.astype(int)), (3, z["loss3"]), (5, z["loss5"]), (10, loss)]:
        rows["cutoffs"].append(
            dict(
                **info,
                k=k,
                n_changed=np.count_nonzero(d),
                fraction_changed=(d > 0).mean(),
                mean_replaced=d.mean(),
                mean_overlap=1 - d.mean() / k,
                mean_jaccard=jaccard(d, k).mean(),
            )
        )
    columns = dict(
        gain_vs_empty=gain,
        shift_vs_empty=shift,
        P2_top1=top,
        P2_loss=loss,
        P2_fixed_swaps=change & fixed,
        fixed_n=fixed,
        vs_default=p1 - z["D_score"],
    )
    ratios = {"P2_changed_given_fixed": ("P2_fixed_swaps", "fixed_n")}
    for a in ("P2", "P5", "P6", "P7", "P8"):
        columns[a + "_changed"] = z[a + "_loss"] > 0
        columns[a + "_delta"] = z[a + "_score"] - p1
    for label in ("delta", "changed"):
        columns["new_" + label] = np.mean([columns[f"P{i}_{label}"] for i in range(5, 9)], axis=0)
    gap = z["gap"]
    quartile = np.searchsorted(np.quantile(gap, [0.25, 0.5, 0.75]), gap)
    for j in range(4):
        mask = quartile == j
        rows["margins"].append(
            dict(
                **info,
                quartile=j + 1,
                count=mask.sum(),
                gap_min=gap[mask].min() if mask.any() else None,
                gap_max=gap[mask].max() if mask.any() else None,
                changed=fraction(mask, change),
                mean_replaced=fraction(mask, loss),
                top1=fraction(mask, top),
                top5_exit=fraction(mask, z["top5_exit"]),
            )
        )
        columns[f"g{j}_n"] = mask
        columns[f"g{j}_changed"] = mask & change
        ratios[f"q{j + 1}_changed"] = (f"g{j}_changed", f"g{j}_n")
    quintile = np.searchsorted(np.quantile(shift, [0.2, 0.4, 0.6, 0.8]), shift)
    for j in range(5):
        mask = quintile == j
        rows["shift_bins"].append(
            dict(
                **info,
                quintile=j + 1,
                count=mask.sum(),
                mean_distance=fraction(mask, shift),
                mean_gain=fraction(mask, gain),
                mean_absolute_difference=fraction(mask, np.abs(gain)),
            )
        )
    period = z["period_loss"] > 0
    columns.update(
        period_changed=period,
        period_delta=z["period_score"] - p1,
        verb_minus_period=change.astype(float) - period,
    )
    rows["punctuation"].append(
        dict(
            **info,
            base_order_difference=z["order_drift"].sum() if "order_drift" in z else None,
            base_set_difference=z["set_drift"].sum() if "set_drift" in z else None,
            shifted=z["period_shift"].mean(),
            punctuation_changed=period.mean(),
            verb_changed=change.mean(),
            difference=columns["verb_minus_period"].mean(),
            punctuation_delta=columns["period_delta"].mean(),
            punctuation_top1=z["period_top1"].mean(),
        )
    )
    ci = cluster_ci(columns, cl, draws, SEED, ratios)
    for metric, val in sorted(ci.items()):
        if metric in ("vs_default", "fixed_n") or metric.startswith(("g0_", "g1_", "g2_", "g3_")):
            continue
        lo, hi = val["ci95"] or (None, None)
        rows["bounds"].append(dict(**info, metric=metric, mean=val["mean"], lo=lo, hi=hi))
    rows["task_answers"].append(
        dict(
            **info,
            rank_by_shift=None,
            **intervals(
                ci, dict(shift="shift_vs_empty", gain="gain_vs_empty", vs_default="vs_default")
            ),
            **{c: scores[c] for c in ["P0", "D", "P1", "P2", "P3", "P4"]},
            range_P1_P4=spread4,
            high_n=mask.sum(),
            high_shift=fraction(mask, shift),
            high_gain=fraction(mask, gain),
        )
    )
    extra = [columns[f"P{i}_changed"].mean() for i in range(5, 9)]
    rows["main"].append(
        dict(
            **info,
            gallery=gallery,
            clusters=len(set(cl)),
            default=scores["D"],
            empty=scores["P0"],
            task_score=scores["P1"],
            P1_shift=shift.mean(),
            P1_gain=gain.mean(),
            P2_change=change.mean(),
            n_changed=change.sum(),
            P2_loss=loss.mean(),
            P2_top1=top.mean(),
            P2_delta=columns["P2_delta"].mean(),
            fixed_den=fixed.sum(),
            fixed_num=(fixed & change).sum(),
            fixed_changed=fraction(fixed, change),
            q1=fraction(quartile == 0, change),
            q4=fraction(quartile == 3, change),
            boundary_ties=z["tie"].sum(),
            changed_excluding_ties=fraction(~z["tie"], change),
            exits_top5=z["top5_exit"].mean(),
            only_rank10_given_changed=fraction(change, z["only_tenth"]),
            double_miss_share=loss[z["miss"]].sum() / loss.sum() if loss.sum() else None,
            new_changed=columns["new_changed"].mean(),
            new_delta=columns["new_delta"].mean(),
            minimum_new_change=min(extra),
            maximum_new_change=max(extra),
        )
    )


def prefix(key, items, rows, draws):
    """Filter all models by the same CLIP context mask, with paired bootstrap draws."""
    cl = next(iter(items.values()))["cluster"]
    for m, z in items.items():
        require(np.array_equal(cl, z["cluster"]), "Unpaired samples")
        rows["checks"].append(
            dict(
                model=m,
                task=key,
                n=len(cl),
                truncated=z["truncated"].sum(),
                base_rank_drift=z["prefix_drift"].sum() if "prefix_drift" in z else None,
            )
        )
    requests = [("full", np.ones(len(cl), bool))]
    if "clip" in items:
        requests.append(("untruncated", ~items["clip"]["truncated"]))
    for subset, keep in requests:
        inputs = {}
        bases = {}
        for m, z in items.items():
            bases[m] = z["D_score" if m == "clip" else "P0_score"][keep]
            inputs[m + "_shift"] = z["prefix_shift"][keep]
            inputs[m + "_gain"] = z["prefix_score"][keep] - bases[m]
        if "clip" in items:
            for m in items:
                if m != "clip":
                    inputs[m + "_difference"] = inputs[m + "_gain"] - inputs["clip_gain"]
        ci = cluster_ci(inputs, list(map(str, cl[keep])), draws, SEED)
        for m, z in items.items():
            vs = "gain_difference_vs_CLIP"
            contrast = (
                intervals(ci, {vs: m + "_difference"})
                if m + "_difference" in ci
                else {vs + s: None for s in ("", "_lo", "_hi")}
            )
            rows["prefix_answers"].append(
                dict(
                    dataset=NAMES[key],
                    model=m,
                    task=key,
                    sample=subset,
                    n=keep.sum(),
                    baseline=bases[m].mean(),
                    prefix=z["prefix_score"][keep].mean(),
                    **intervals(ci, dict(shift=m + "_shift", gain=m + "_gain")),
                    **contrast,
                )
            )
