"""Resumable, single-request runner; local model calls use the existing harness."""

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .world import actor, advance, baseline, initial, parse, prompt, summarize

MODEL = "pipenetwork/Inkling-2-Mini-MLX-bf16"


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def run(args, seed):
    import fcntl

    directory = args.out / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / ".lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(__file__).parent.glob("*.py") if not p.name.startswith("test_")}
    config = {"policy": args.policy, "seed": seed, "rounds": args.rounds, "model": MODEL,
              "temperature": 1.0, "max_tokens": args.max_tokens, "effort": "low",
              "base_url": args.base_url, "source_sha256": sources}
    manifest = directory / "config.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["config"] != config:
            raise ValueError(f"Configuration/source changed: use a new output directory: {directory}")
    else:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        write_json(manifest, {"config": config, "git_sha": sha,
                             "created_utc": datetime.now(timezone.utc).isoformat()})
        for p in Path(__file__).parent.glob("*.py"):
            if p.name in sources:
                snapshot = directory / "source"
                snapshot.mkdir(exist_ok=True)
                (snapshot / p.name).write_bytes(p.read_bytes())
    log = directory / "events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    state = initial(seed, args.rounds)
    for event in events:
        expected, outcome = advance(state, event["decision"])
        if expected != event["after"] or outcome != event["outcome"] or event["before"] != state:
            raise ValueError(f"Replay mismatch at step {state['step']}")
        state = expected
    new_turns = 0
    while actor(state) is not None and (args.max_turns is None or new_turns < args.max_turns):
        event = {"before": state, "utc": datetime.now(timezone.utc).isoformat()}
        if args.policy == "local":
            from harness import llm_call

            text = prompt(state)
            response = llm_call(text, provider="local", model=MODEL, temperature=1.0,
                                max_tokens=args.max_tokens, reasoning_effort="low",
                                base_url=args.base_url, timeout=240,
                                seed=seed * 10000 + state["step"])
            decision = parse(response.text)
            event.update(prompt=text, response=response.text, tokens_out=response.tokens_out,
                         tokens_in=response.tokens_in, latency_s=response.latency_s,
                         finish=response.metadata.get("finish_reason"))
        else:
            decision = baseline(state, args.policy)
        after, outcome = advance(state, decision)
        event.update(decision=decision, outcome=outcome, after=after)
        with log.open("a") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        events.append(event)
        state = after
        new_turns += 1
        write_json(directory / "summary.json", summarize(state, events))
        if args.policy == "local":
            print(json.dumps({"step": state["step"], "round": state["round"], **outcome}), flush=True)
    summary = summarize(state, events)
    write_json(directory / "summary.json", summary)
    print(args.policy, json.dumps(summary), flush=True)
    lock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=("local", "random", "conservative"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    args = parser.parse_args()
    if args.rounds < 1 or (args.max_turns is not None and args.max_turns < 1):
        parser.error("rounds and max-turns must be positive")
    for seed in args.seeds:
        run(args, seed)


if __name__ == "__main__":
    main()
