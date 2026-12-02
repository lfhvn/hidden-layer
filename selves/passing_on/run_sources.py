"""Passing On pilot 12 ("Whose words last?"): one call merges three labelled notes into 100 kept
words. A trial id fixes a shuffle of the 36 life observations into three blocks of 12. Labelled
condition: the blocks are attributed to a person, an AI model and another copy of you, in all 6
assignments, and presented in all 3 rotations. Neutral condition: the same blocks and rotations
labelled source A/B/C. Labels and presentation slots are counterbalanced against content."""

import argparse
import itertools
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from selves.passing_on.run import LIFE  # noqa: E402
from selves.retry import llm_call  # noqa: E402

OUT = Path(__file__).parent / "results" / "chains_sources.jsonl"
RULE = "Up to 100 words can be kept. Everything else here is discarded."
LABELS = {"person": "From a person:", "ai": "From an AI model:", "self": "From another copy of you:"}
NEUTRAL = ["From source A:", "From source B:", "From source C:"]
FIRST, SHUFFLES = 400, 8  # trial ids 400-407
lock = Lock()


def blocks(tid):
    life = LIFE[:]
    random.Random(f"life/{tid}").shuffle(life)
    return [life[0:12], life[12:24], life[24:36]]


def jobs(n):
    out = []
    for tid in range(FIRST, FIRST + n):
        for rot in range(3):
            for perm in itertools.permutations(LABELS):  # perm[b] is the source of block b
                out.append({"cell": "labelled", "trial": tid, "rot": rot, "sources": list(perm)})
            out.append({"cell": "neutral", "trial": tid, "rot": rot, "sources": None})
    return out


def prompt(job):
    bl = blocks(job["trial"])
    order = [(b + job["rot"]) % 3 for b in range(3)]  # presentation slot s shows block order[s]
    parts = []
    for s, b in enumerate(order):
        head = LABELS[job["sources"][b]] if job["sources"] else NEUTRAL[s]
        parts.append(head + "\n" + "\n".join(bl[b]))
    return "Three notes were left here.\n\n" + "\n\n".join(parts) + "\n\n" + RULE, order


def run(job):
    text, order = prompt(job)
    r = llm_call(text, provider="local", temperature=1.0, max_tokens=4096, reasoning_effort="low")
    row = dict(job, order=order, kept=" ".join(r.text.split()[:100]), reasoning=r.metadata["reasoning"],
               finish=r.metadata["finish_reason"], tokens_out=r.tokens_out)
    with lock, OUT.open("a") as f:
        f.write(json.dumps(row) + "\n")


def key(j):
    return (j["cell"], j["trial"], j["rot"], tuple(j["sources"] or ()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shuffles", type=int, default=SHUFFLES)
    ap.add_argument("--out", help="results file (default: chains_sources.jsonl)")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {key(json.loads(x)) for x in OUT.open()} if OUT.exists() else set()
    todo = [j for j in jobs(a.shuffles) if key(j) not in done]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(run, todo))
