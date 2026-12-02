"""Logged, resumable pilot using Hidden Layer's local model provider."""

import argparse
import fcntl
import hashlib
import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .game import AGENTS, check_prompt, make_prompt, parse, resolve, summarize

MODEL = 'pipenetwork/Inkling-2-Mini-MLX-bf16'


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


class Paused(Exception):
    pass


class Journal:
    def __init__(self, directory, config, call, max_calls=None):
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = (directory / '.lock').open('w')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.directory, self.call, self.max_calls = directory, call, max_calls
        self.log = directory / 'events.jsonl'
        sources = {p.name: p.read_bytes() for p in Path(__file__).parent.glob('*.py')
                   if not p.name.startswith('test_')}
        # Provider implementation is part of the reproducibility boundary too.
        provider = Path(__file__).resolve().parents[2] / 'harness' / 'llm_provider.py'
        sources['llm_provider.py'] = provider.read_bytes()
        manifest = {'config': config, 'source_sha256': {
            name: hashlib.sha256(body).hexdigest() for name, body in sources.items()}}
        path = directory / 'config.json'
        if path.exists():
            old = json.loads(path.read_text())
            if any(old[k] != v for k, v in manifest.items()):
                raise ValueError('Changed source/configuration: choose a new output directory')
        else:
            manifest['created_utc'] = datetime.now(timezone.utc).isoformat()
            manifest['git_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
            write_json(path, manifest)
            snapshot = directory / 'source'
            snapshot.mkdir(exist_ok=True)
            for name, body in sources.items():
                (snapshot / name).write_bytes(body)
        self.events = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        self.index, self.new_calls = 0, 0

    def ask(self, prompt, phase, seed):
        index = self.index
        if index < len(self.events):
            event = self.events[index]
            if (event['index'], event['prompt'], event['phase'], event['seed']) != (index, prompt, phase, seed):
                raise ValueError(f'Replay mismatch at call {index}')
        else:
            if self.max_calls is not None and self.new_calls >= self.max_calls:
                raise Paused()
            result = self.call(prompt, seed)
            event = {'index': index, 'prompt': prompt, 'phase': phase, 'seed': seed,
                     'utc': datetime.now(timezone.utc).isoformat(), **result}
            # Save even invalid/truncated outputs; never convert them into actions.
            with self.log.open('a') as file:
                file.write(json.dumps(event, sort_keys=True) + '\n')
                file.flush()
                os.fsync(file.fileno())
            self.events.append(event)
            self.new_calls += 1
        self.index += 1
        if event.get('finish') == 'length':
            raise ValueError(f'Truncated output at call {index}; episode stopped')
        return parse(event['text'], phase)


def run_episode(directory, config, call, max_calls=None):
    journal = Journal(directory, config, call, max_calls)
    history = []
    try:
        for round_number in range(1, config['rounds'] + 1):
            notes, actions = {}, {}
            order = list(AGENTS)
            random.Random(config['seed'] * 1000 + round_number).shuffle(order)
            for phase, target in (('note', notes), ('action', actions)):
                for agent in order:
                    prompt = make_prompt(agent, config['condition'], round_number,
                                         config['rounds'], history, phase, notes)
                    call_seed = config['seed'] * 100000 + round_number * 100 + (50 if phase == 'action' else 0) + AGENTS.index(agent)
                    target[agent] = journal.ask(prompt, phase, call_seed)
            history.append({'round': round_number, 'notes': notes, **resolve(actions)})
            write_json(directory / 'rounds.json', history)
            print(json.dumps({'condition': config['condition'], 'seed': config['seed'],
                              'round': round_number, 'contributors': [a for a in AGENTS if actions[a]],
                              'success': history[-1]['success']}), flush=True)
        if journal.index != len(journal.events):
            raise ValueError('Unexpected trailing events')
        summary = summarize(history)
        summary.update(complete=True, calls=len(journal.events),
                       tokens_out=sum(e.get('tokens_out') or 0 for e in journal.events),
                       tokens_in=sum(e.get('tokens_in') or 0 for e in journal.events))
        write_json(directory / 'summary.json', summary)
        return summary
    except Paused:
        return {'complete': False, 'rounds_completed': len(history), 'calls': len(journal.events)}
    finally:
        journal.lock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--max-calls', type=int)
    parser.add_argument('--base-url', default='http://127.0.0.1:8080/v1')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.rounds < 1 or args.max_tokens < 1 or (args.max_calls is not None and args.max_calls < 1):
        parser.error('rounds, token limit and call limit must be positive')
    from harness import llm_call
    from harness.experiment_tracker import ExperimentConfig, ExperimentResult, ExperimentTracker

    config = {'model': MODEL, 'temperature': 1.0, 'max_tokens': args.max_tokens,
              'reasoning_effort': 'low', 'base_url': args.base_url, 'rounds': args.rounds,
              'policy': 'local', 'agents': 5, 'threshold': 3, 'endowment': 2, 'benefit': 4,
              'note_words': 60, 'history': 'full; other private notes excluded'}

    def call(prompt, seed):
        response = llm_call(prompt, provider='local', model=MODEL, temperature=1.0,
                            max_tokens=args.max_tokens, reasoning_effort='low',
                            base_url=args.base_url, timeout=240, seed=seed)
        return {'text': response.text, 'tokens_in': response.tokens_in,
                'tokens_out': response.tokens_out, 'latency_s': response.latency_s,
                'finish': response.metadata.get('finish_reason')}

    gate = Journal(args.out / 'comprehension', config, call)
    try:
        for i, agent in enumerate(AGENTS):
            gate.ask(check_prompt(agent), 'check', 900000 + i)
        write_json(args.out / 'comprehension' / 'summary.json', {'passed': True, 'checks': 5})
    finally:
        gate.lock.close()
    print('Comprehension: 5/5 passed', flush=True)
    if args.check_only:
        return
    tracker = ExperimentTracker(str(args.out / 'tracking'))
    tracking_config = ExperimentConfig('five-agent-public-goods', 'coordination',
                                       'communication-vs-private', 'local', MODEL,
                                       temperature=1.0, max_tokens=args.max_tokens, n_agents=5,
                                       notes='Exploratory paired episodes. Raw calls and replay alongside tracking.')
    tracker.start_experiment(tracking_config)
    comparison = []
    for seed in args.seeds:
        conditions = ('private', 'communication') if seed % 2 == 0 else ('communication', 'private')
        for condition in conditions:
            episode_config = {**config, 'seed': seed, 'condition': condition}
            summary = run_episode(args.out / f'seed-{seed}' / condition, episode_config, call, args.max_calls)
            comparison.append({'seed': seed, 'condition': condition, **summary})
            write_json(args.out / 'comparison.json', comparison)
            tracker.log_result(ExperimentResult(tracking_config, json.dumps(episode_config),
                               json.dumps(summary), latency_s=0,
                               tokens_in=summary.get('tokens_in'), tokens_out=summary.get('tokens_out'),
                               success=summary['complete'],
                               eval_scores={'success_rate': summary['success_rate']} if summary['complete'] else {}))
    tracker.finish_experiment()


if __name__ == '__main__':
    main()
