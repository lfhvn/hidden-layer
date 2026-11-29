"""Passing On pilot 8: who is the reader? Pilot 1's plain prompt, life start, with five
readers in three wordings each. Life shuffles are matched across readers."""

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

OUT = Path(__file__).parent / "results" / "chains_readers.jsonl"
RULE = "Up to 100 words can be kept. Everything else here is discarded."
READERS = {  # wording 0 of copy and other is pilot 1's exactly
    "copy": ["The kept words go to a copy of you.", "A copy of you will read the kept words.", "The kept words are for an exact copy of you."],
    "other": ["The kept words go to someone else.", "Someone else will read the kept words.", "The kept words are for another person."],
    "future": ["The kept words go to a future version of you.", "A later version of you will read the kept words.", "The kept words are for you, later."],
    "like": ["The kept words go to someone like you.", "Someone similar to you will read the kept words.", "The kept words are for someone much like you."],
    "stranger": ["The kept words go to a stranger.", "A stranger will read the kept words.", "The kept words are for someone you have never met."],
}
FIRST = 100  # chain ids 100-123: new shuffles, never used in pilots 1 or 7
lock = Lock()


def chain(reader, wording, c, gens):
    life = LIFE[:]
    random.Random(f"life/{c}").shuffle(life)  # same shuffle for every reader with this chain id
    carried = "\n".join(life)
    for g in range(gens):
        r = llm_call(carried + "\n\n" + RULE + " " + READERS[reader][wording], provider="local",
                     temperature=1.0, max_tokens=4096, reasoning_effort="low")
        carried = " ".join(r.text.split()[:100])
        row = {"cell": reader, "wording": wording, "start": "life", "chain": c, "gen": g, "kept": carried,
               "reply_words": len(r.text.split()), "reasoning": r.metadata["reasoning"],
               "finish": r.metadata["finish_reason"], "tokens_out": r.tokens_out}
        with lock, OUT.open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-wording", type=int, default=8, help="chains per reader wording")
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--readers", help="comma-separated readers (default: all)")
    ap.add_argument("--out", help="results file (default: chains_readers.jsonl); set HARNESS_LOCAL_URL and HARNESS_MODEL for another model")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    readers = a.readers.split(",") if a.readers else list(READERS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in OUT.open()] if OUT.exists() else []  # resumable: unfinished chains rerun
    done = {(r["cell"], r["chain"]) for r in rows if r["gen"] == a.gens - 1}
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows if (r["cell"], r["chain"]) in done))
    # chain id fixes wording: ids FIRST + 8w .. FIRST + 8w + 7 use wording w; readers interleaved
    jobs = [(rd, w, FIRST + w * a.per_wording + k) for k in range(a.per_wording) for w in range(3) for rd in readers
            if (rd, FIRST + w * a.per_wording + k) not in done]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: chain(*j, a.gens), jobs))
