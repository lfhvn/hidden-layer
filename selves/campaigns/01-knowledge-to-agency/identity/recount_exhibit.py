"""Rebuild the paired tally exhibit from counts grouped by history seed."""

import csv
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent


def exhibit():
    published = json.loads((HERE / "recount_summary.json").read_text())
    groups = {model: {} for model in published}
    with (HERE / "recount_pairs.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            model = row.pop("model")
            seed = int(row.pop("seed"))
            counts = Counter({key: int(value) for key, value in row.items()})
            if seed in groups[model] or min(counts.values()) < 0 or sum(counts.values()) != 8:
                raise ValueError(f"Invalid matched group for {model}, seed {seed}")
            groups[model][seed] = counts

    print("| Model | Subtotals alone | With false total | Correct → wrong | Wrong → correct |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for model, seeds in groups.items():
        if set(seeds) != set(range(360, 372)):
            raise ValueError(f"Unexpected history seeds for {model}")
        totals = sum(seeds.values(), Counter())
        before = totals["both_correct"] + totals["correct_to_wrong"]
        after = totals["both_correct"] + totals["wrong_to_correct"]
        n = sum(totals.values())
        reference = published[model]["all"]
        if (n, before, after) != (reference["n"], reference["blocks"], reference["conflict"]):
            raise ValueError(f"Counts disagree with the published analysis for {model}")
        # The original scorer measures the reverse comparison, removing the tally.
        contrast = published[model]["blocks_minus_conflict"]
        lost, fixed = totals["correct_to_wrong"], totals["wrong_to_correct"]
        if (lost, fixed) != (contrast["gains"], contrast["losses"]):
            raise ValueError(f"Paired changes disagree for {model}")
        label = {"inkling": "Inkling 2 Mini", "gemma": "Gemma 4"}[model]
        print(f"| {label} | {before}/{n} | {after}/{n} | {lost} | {fixed} |")


if __name__ == "__main__":
    exhibit()
