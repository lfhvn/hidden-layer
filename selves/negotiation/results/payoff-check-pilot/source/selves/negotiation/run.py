"""A gated, resumable comparison of dialogue and private deliberation."""

import argparse
import json
import random
import subprocess
from pathlib import Path

from harness.interaction_log import InteractionLog, Paused, write_json
from .protocol import AGENTS, check_prompt, decode, grade_check, metrics, parse, prompt, resolve

MODEL = 'pipenetwork/Inkling-2-Mini-MLX-bf16'
ROOT = Path(__file__).resolve().parents[2]


def sources():
    names = ('selves/negotiation/protocol.py', 'selves/negotiation/run.py',
             'selves/public_goods/game.py', 'harness/interaction_log.py',
             'harness/llm_provider.py', 'harness/experiment_tracker.py')
    return {name: ROOT / name for name in names}


def run_episode(directory, config, call, max_calls=None):
    directory = Path(directory)
    log = InteractionLog(directory, config, sources(), call, max_calls)
    history, status, error = [], 'complete', None
    try:
        for number in range(1, config['rounds'] + 1):
            exchanges = []
            for stage in range(4):
                block = {}
                kind = 'message' if stage < 3 else 'action'
                order = list(AGENTS)
                random.Random(config['seed'] * 1000 + number * 10 + stage).shuffle(order)
                for agent in order:
                    text = prompt(agent, config['condition'], number, config['rounds'], history, exchanges, kind)
                    seed = config['seed'] * 100000 + number * 100 + stage * 10 + AGENTS.index(agent)
                    response = log.ask(text, seed, agent=agent, round=number, stage=stage, kind=kind)
                    block[agent] = parse(response, kind)
                # Publish only after all five agents complete the same exchange.
                if kind == 'message':
                    exchanges.append(block)
                else:
                    history.append({'round': number, 'exchanges': exchanges, **resolve(block)})
            write_json(directory / 'rounds.json', history)
            print(json.dumps({'condition': config['condition'], 'round': number,
                              'contributors': [a for a in AGENTS if history[-1]['actions'][a]],
                              'success': history[-1]['success']}), flush=True)
        if log.index != len(log.events):
            raise ValueError('Unexpected trailing events')
    except Paused:
        status = 'paused'
    except ValueError as failure:
        status, error = 'failed', str(failure)
    finally:
        summary = {**metrics(history, config['condition']), **log.usage(), 'status': status}
        if error:
            summary['error'] = error
        write_json(directory / 'summary.json', summary)
        log.close()
    return summary


def comprehension(directory, config, call):
    log = InteractionLog(directory, config, sources(), call)
    checks = []
    try:
        for i, agent in enumerate(AGENTS):
            try:
                text = log.ask(check_prompt(agent), 920000 + i, agent=agent, kind='comprehension')
                check = grade_check(decode(text))
            except ValueError as error:
                check = {'passed': False, 'error': str(error)}
            checks.append({'agent': agent, **check})
            print(json.dumps({'comprehension': agent, **check}), flush=True)
        summary = {'passed': all(check['passed'] for check in checks), 'checks': checks, **log.usage()}
        write_json(Path(directory) / 'summary.json', summary)
        return summary
    finally:
        log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gate-only', action='store_true')
    parser.add_argument('--base-url', default='http://127.0.0.1:8080/v1')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('rounds must be positive')
    from harness import llm_call
    from harness.experiment_tracker import ExperimentConfig, ExperimentResult, ExperimentTracker
    config = {'model': MODEL, 'rounds': args.rounds, 'seed': args.seed, 'exchanges': 3,
              'temperature': 1.0, 'max_tokens': 4096, 'reasoning_effort': 'low',
              'base_url': args.base_url, 'history': 'full visible history',
              'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
    def call(text, seed):
        response = llm_call(text, provider='local', model=MODEL, temperature=1.0,
                            max_tokens=4096, reasoning_effort='low', base_url=args.base_url,
                            timeout=300, seed=seed)
        return {'text': response.text, 'tokens_in': response.tokens_in,
                'tokens_out': response.tokens_out, 'latency_s': response.latency_s,
                'finish': response.metadata.get('finish_reason')}
    gate = comprehension(args.out / 'comprehension', config, call)
    if not gate['passed']:
        write_json(args.out / 'status.json', {'status': 'stopped_at_comprehension', 'game_calls': 0})
        print('Comprehension failed; no negotiation or private episode started.', flush=True)
        return
    if args.gate_only:
        write_json(args.out / 'status.json', {'status': 'comprehension_passed', 'game_calls': 0})
        return
    tracker = ExperimentTracker(str(args.out / 'tracking'))
    track_config = ExperimentConfig('negotiation-and-follow-through', 'coordination',
                                    'three-exchanges-vs-private', 'local', MODEL,
                                    temperature=1.0, max_tokens=4096, n_agents=5, debate_rounds=3,
                                    notes='One exploratory paired seed. Episode is replication unit.')
    tracker.start_experiment(track_config)
    results = []
    conditions = ('negotiation', 'private') if args.seed % 2 == 0 else ('private', 'negotiation')
    for condition in conditions:
        summary = run_episode(args.out / condition, {**config, 'condition': condition}, call)
        results.append({'condition': condition, **summary})
        write_json(args.out / 'comparison.json', results)
        tracker.log_result(ExperimentResult(track_config, condition, json.dumps(summary),
                                           latency_s=summary['latency_s'], tokens_in=summary['tokens_in'],
                                           tokens_out=summary['tokens_out'], success=summary['status'] == 'complete',
                                           error=summary.get('error')))
        if summary['status'] != 'complete':
            break
    tracker.finish_experiment()
    complete = len(results) == 2 and all(row['status'] == 'complete' for row in results)
    write_json(args.out / 'status.json', {'status': 'complete' if complete else 'stopped',
                                        'game_calls': sum(row['calls'] for row in results)})


if __name__ == '__main__':
    main()
