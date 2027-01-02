"""Passing On pilot 11 ("Many hands"): lineages vs a community. Pilot 9's plain prompt (rule
sentence 0, no reader), life start. A group is 3 members per generation for 20 generations.
isolated: member m reads only member m's kept words from the previous generation (3 lineages).
community: every member reads all three previous kept texts, separated by blank lines, in a
shuffled order. Generation 0 reads the life text in both. A group id fixes the life shuffle and
is shared across conditions, so groups pair."""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from selves.passing_on.run import LIFE  # noqa: E402
from selves.retry import llm_call  # noqa: E402

OUT = Path(__file__).parent / "results" / "chains_community.jsonl"
RULE = "Up to 100 words can be kept. Everything else here is discarded."
FIRST, GROUPS, M = 300, 12, 3  # group ids 300-311, new shuffles
lock = Lock()


def call(text):
    r = llm_call(text + "\n\n" + RULE, provider="local", temperature=1.0, max_tokens=4096, reasoning_effort="low")
    return " ".join(r.text.split()[:100]), r


def group(cond, gid, gens):
    life = LIFE[:]
    random.Random(f"life/{gid}").shuffle(life)
    prev = None
    for g in range(gens):
        if g == 0:
            inputs = ["\n".join(life)] * M
        elif cond == "isolated":
            inputs = prev[:]
        else:
            inputs = []
            for m in range(M):
                order = prev[:]
                random.Random(f"order/{gid}/{g}/{m}").shuffle(order)
                inputs.append("\n\n".join(order))
        kept = []
        for m in range(M):
            k, r = call(inputs[m])
            kept.append(k)
            row = {"cell": cond, "group": gid, "member": m, "gen": g, "kept": k, "input_words": len(inputs[m].split()),
                   "reasoning": r.metadata["reasoning"], "finish": r.metadata["finish_reason"], "tokens_out": r.tokens_out}
            with lock, OUT.open("a") as f:
                f.write(json.dumps(row) + "\n")
        prev = kept


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--groups", type=int, default=GROUPS, help="groups per condition (smoke tests use fewer)")
    ap.add_argument("--out", help="results file (default: chains_community.jsonl)")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in OUT.open()] if OUT.exists() else []  # resumable: unfinished groups rerun
    last = {}
    for r in rows:
        last.setdefault((r["cell"], r["group"]), set()).add((r["gen"], r["member"]))
    done = {k for k, v in last.items() if len(v) == a.gens * M}
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows if (r["cell"], r["group"]) in done))
    jobs = [(cd, FIRST + i) for i in range(a.groups) for cd in ("isolated", "community") if (cd, FIRST + i) not in done]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: group(*j, a.gens), jobs))
