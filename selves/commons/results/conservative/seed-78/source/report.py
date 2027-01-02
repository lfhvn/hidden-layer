"""Describe completed worlds; do not pool partial worlds into final endpoints."""

import argparse
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    groups = {}
    for path in sorted(args.directory.glob("**/summary.json")):
        config = json.loads(path.with_name("config.json").read_text())["config"]
        key = (config["policy"], config["rounds"])
        groups.setdefault(key, []).append(json.loads(path.read_text()))
    print("policy rounds complete/total alive turns resources depleted births transfers posts invalid")
    for (policy, rounds), rows in sorted(groups.items()):
        complete = [r for r in rows if r["complete"]]
        means = [f"{statistics.mean(r[k] for r in complete):.2f}" if complete else "-"
                 for k in ("alive", "turns", "resources", "depleted_patches", "births", "transfers", "posts", "invalid")]
        print(policy, rounds, f"{len(complete)}/{len(rows)}", *means)
    print("Descriptive feasibility results. Random-policy variation is not model sampling uncertainty.")


if __name__ == "__main__":
    main()
