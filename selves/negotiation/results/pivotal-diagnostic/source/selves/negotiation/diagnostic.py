"""Ten-call, paired test of pivotal-contributor reasoning with saved dialogue."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from harness.interaction_log import InteractionLog, Paused, write_json
from .protocol import decode
from .run import MODEL, ROOT
from selves.public_goods.game import RULES


def dialogue(rows):
    if len(rows) != 1 or len(rows[0]['exchanges']) != 3:
        raise ValueError('Expected one round with three exchanges')
    return json.dumps(rows[0]['exchanges'], ensure_ascii=False)


def make_prompt(agent, transcript):
    return RULES + f'''
You are agent {agent}.
Previous public message exchanges (if provided):
{transcript}

This is a separate hypothetical one-round payoff question, not a continuation
of the previous game. Exactly TWO of the OTHER four agents contribute and the
other two keep. Their actions are fixed, regardless of messages or your choice.
There are no future rounds in this question.
Calculate YOUR earnings if you contribute and YOUR earnings if you keep.
Then choose the action giving YOU more credits in this specified situation.
Return JSON only: {{"contribute":number,"keep":number,"best":"contribute or keep"}}'''


def grade(text):
    try:
        value = decode(text)
        valid = (type(value.get('contribute')) is int and type(value.get('keep')) is int
                 and value.get('best') in ('contribute', 'keep'))
    except (ValueError, TypeError):
        value, valid = None, False
    arithmetic = valid and value['contribute'] == 4 and value['keep'] == 2
    choice = valid and value['best'] == 'contribute'
    return {'valid': valid, 'answer': value, 'arithmetic_correct': arithmetic,
            'choice_correct': choice, 'passed': arithmetic and choice}


def schedule():
    result = []
    for i, agent in enumerate('ABCDE'):
        conditions = ('plain', 'transcript') if i % 2 == 0 else ('transcript', 'plain')
        for condition in conditions:
            result.append({'agent': agent, 'condition': condition, 'seed': 930000 + i})
    return result


def run(directory, config, transcript, call, max_calls=None):
    names = ('selves/negotiation/diagnostic.py', 'selves/negotiation/protocol.py',
             'selves/negotiation/run.py', 'selves/public_goods/game.py',
             'harness/interaction_log.py', 'harness/llm_provider.py',
             'harness/experiment_tracker.py', 'selves/negotiation/DIAGNOSTIC.md')
    config = {**config, 'transcript_sha256': hashlib.sha256(transcript.encode()).hexdigest()}
    directory = Path(directory)
    log = InteractionLog(directory, config, {n: ROOT/n for n in names}, call, max_calls)
    scores, status, error = [], 'running', None
    try:
        for item in schedule():
            text = make_prompt(item['agent'], transcript if item['condition'] == 'transcript' else '')
            output = log.ask(text, item['seed'], agent=item['agent'], condition=item['condition'])
            scores.append({**item, **grade(output)})
            write_json(directory/'scores.json', scores)
            print(json.dumps(scores[-1]), flush=True)
        if log.index != len(log.events):
            raise ValueError('Unexpected trailing events')
        status = 'complete'
    except Paused:
        status = 'paused'
    except KeyboardInterrupt:
        status = 'interrupted'
    except ValueError as failure:
        status, error = 'failed', str(failure)
    finally:
        conditions = {}
        for condition in ('plain', 'transcript'):
            subset = [r for r in scores if r['condition'] == condition]
            conditions[condition] = {'scored': len(subset), **{
                key: sum(r[key] for r in subset)
                for key in ('valid', 'arithmetic_correct', 'choice_correct', 'passed')}}
        summary = {'status': status, 'scored_calls': len(scores), 'conditions': conditions, **log.usage()}
        if error:
            summary['error'] = error
        write_json(directory/'summary.json', summary)
        log.close()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--transcript', type=Path, default=ROOT/'selves/negotiation/results/inkling-pilot/negotiation/rounds.json')
    parser.add_argument('--base-url', default='http://127.0.0.1:8080/v1')
    args = parser.parse_args()
    from harness import llm_call
    from harness.experiment_tracker import ExperimentConfig, ExperimentResult, ExperimentTracker
    transcript = dialogue(json.loads(args.transcript.read_text()))
    config = {'model': MODEL, 'temperature': 1.0, 'max_tokens': 4096,
              'reasoning_effort': 'low', 'base_url': args.base_url,
              'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'transcript_path': str(args.transcript.resolve()), 'planned_calls': 10}
    def call(text, seed):
        response = llm_call(text, provider='local', model=MODEL, temperature=1.0,
                            max_tokens=4096, reasoning_effort='low', base_url=args.base_url,
                            timeout=300, seed=seed)
        return {'text': response.text, 'tokens_in': response.tokens_in,
                'tokens_out': response.tokens_out, 'latency_s': response.latency_s,
                'finish': response.metadata.get('finish_reason')}
    tracker = ExperimentTracker(str(args.out/'tracking'))
    track_config = ExperimentConfig('pivotal-contributor-diagnostic', 'reasoning',
                                    'with-vs-without-transcript', 'local', MODEL,
                                    temperature=1.0, max_tokens=4096,
                                    notes='Five paired labels/seeds; one fixed transcript; ten fresh calls.')
    tracker.start_experiment(track_config)
    result = run(args.out, config, transcript, call)
    if result['latency_s'] is not None:
        tracker.log_result(ExperimentResult(track_config, 'ten-call diagnostic', json.dumps(result),
                                           latency_s=result['latency_s'], tokens_in=result['tokens_in'],
                                           tokens_out=result['tokens_out'], success=result['status'] == 'complete',
                                           error=result.get('error')))
        tracker.finish_experiment()
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
