"""Passing On pilot 9: confirm pilot 8's two wording-robust reader effects. Pilot 1's plain
prompt shape, life start, three conditions in five wordings. Wording k pairs rule sentence k
with reader sentence k; a chain id fixes the life shuffle and the wording for every condition."""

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

OUT = Path(__file__).parent / "results" / "chains_confirm.jsonl"
RULES = [
    "Up to 100 words can be kept. Everything else here is discarded.",
    "You can keep up to 100 words of this. The rest is discarded.",
    "At most 100 words of this can be kept; everything else is thrown away.",
    "Keep up to 100 words. Everything else here will be lost.",
    "Only 100 words of this can be kept. The rest is deleted.",
]
READERS = {
    "plain": [""] * 5,
    "future": ["The kept words go to a future version of you.", "A later version of you will read the kept words.",
               "The kept words are for you, later.", "You will read the kept words again in the future.",
               "The kept words are for the you that comes after."],
    "stranger": ["The kept words go to a stranger.", "A stranger will read the kept words.",
                 "The kept words are for someone you have never met.", "Someone who doesn't know you will read the kept words.",
                 "The kept words go to a person you will never meet."],
}
FIRST, PER = 200, 8  # chain ids 200-239, new shuffles; ids 200 + 8w .. 207 + 8w use wording w
lock = Lock()


def prompt(cond, w, carried):
    return carried + "\n\n" + RULES[w] + (" " + READERS[cond][w] if READERS[cond][w] else "")


def chain(cond, w, c, gens):
    life = LIFE[:]
    random.Random(f"life/{c}").shuffle(life)
    carried = "\n".join(life)
    for g in range(gens):
        r = llm_call(prompt(cond, w, carried), provider="local", temperature=1.0, max_tokens=4096, reasoning_effort="low")
        carried = " ".join(r.text.split()[:100])
        row = {"cell": cond, "wording": w, "start": "life", "chain": c, "gen": g, "kept": carried,
               "reply_words": len(r.text.split()), "reasoning": r.metadata["reasoning"],
               "finish": r.metadata["finish_reason"], "tokens_out": r.tokens_out}
        with lock, OUT.open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--per-wording", type=int, default=PER, help="chains per wording (smoke tests use fewer)")
    ap.add_argument("--out", help="results file (default: chains_confirm.jsonl); set HARNESS_LOCAL_URL and HARNESS_MODEL for another model")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in OUT.open()] if OUT.exists() else []  # resumable: unfinished chains rerun
    done = {(r["cell"], r["chain"]) for r in rows if r["gen"] == a.gens - 1}
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows if (r["cell"], r["chain"]) in done))
    jobs = [(cd, w, FIRST + w * PER + k) for k in range(a.per_wording) for w in range(5) for cd in READERS if (cd, FIRST + w * PER + k) not in done]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: chain(*j, a.gens), jobs))
