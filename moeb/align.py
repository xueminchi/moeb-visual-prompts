"""Export the two reference choices in the proposed MTEB #5363 long format."""

import csv


def export(folder, prompts):
    with (folder / "conditions.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    output = []
    seen = set()
    for row in rows:
        m, t, arm = row["model"], row["task_id"], row["condition"]
        ident = (m, t, arm)
        key = "D_" + m if arm == "D" else arm
        if row["prompt"] != prompts[t][key] or ident in seen:
            raise ValueError(ident)
        seen.add(ident)
        output.append(
            dict(
                model=row["model_id"],
                task=t,
                condition=arm,
                n=row["n"],
                ndcg_at_10=row["ndcg_at_10"],
                mean_cosine_distance_vs_P0=row["shift_vs_P0"],
                mean_cosine_distance_vs_D=row["shift_vs_D"],
                mean_cosine_distance_vs_P1=row["shift_vs_P1"],
                jaccard_at_10_vs_P1=row["jaccard_vs_P1"],
                ndcg_range_P1_P4=row["ndcg_range_P1_P4"],
                delta_vs_P0=row["delta_vs_P0"],
                delta_vs_D=row["delta_vs_D"],
                delta_vs_P1=row["delta_vs_P1"],
                prompt=row["prompt"],
            )
        )
    with (folder / "aligned.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    print(len(output), "condition rows verified and exported")
