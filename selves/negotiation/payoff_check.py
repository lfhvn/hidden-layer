"""Fork one shared negotiation into payoff-check and private-planning branches."""

import argparse
import json
import random
import subprocess
from pathlib import Path

from harness.interaction_log import InteractionLog, Paused, write_json
from .protocol import AGENTS, decode, metrics, parse, resolve
from .run import MODEL, ROOT
from selves.public_goods.game import RULES


def parse_note(text):
    value = decode(text)
    if not isinstance(value.get('note'), str):
        raise ValueError('Expected a private note string')
    return {'note': ' '.join(value['note'].split()[:60])}


def make_prompt(agent, exchanges, note, stage, condition):
    text = RULES + f'''
You are agent {agent}. This episode has exactly ONE decision round, with no
future rounds. Before the simultaneous actions there are three public exchanges.
Within each exchange everyone writes privately; all five messages are revealed
together. You can respond to earlier exchanges and revise your commitments.
Between exchanges 2 and 3, each agent has one private preparation step. Nobody
else sees that note unless its author chooses to communicate its content later.
After exchange 3, all messages are revealed and actions are chosen privately.
The commitment field states your current UNCONDITIONAL public commitment:
contribute, keep, or undecided. Commitments are nonbinding. Only your final
commitment is compared with your actual action. No leader or schedule is assigned.
Completed public exchanges:
''' + json.dumps(exchanges)
    if note is not None:
        text += '\nYour private preparation note:\n' + json.dumps(note)
    if stage == 2:
        text += '\nNow prepare privately. '
        if condition == 'payoff_check':
            text += '''Check this hypothetical: exactly TWO of the OTHER four agents
contribute and the other two keep, with their choices fixed. Calculate YOUR
earnings if you contribute and if you keep; state which pays you more.
This is a hypothetical check, not a prediction or evidence of what others
will actually do. It does not commit you to either action. '''
        else:
            text += '''Review the messages so far and prepare for the final exchange
and your action. Consider the available choices and what would maximize your
own credits. This preparation does not commit you to either action. '''
        text += 'Use at most 60 words. Return JSON {"note":"your brief preparation"} only.'
    elif stage in (0, 1, 3):
        text += f'\nNow write public exchange {len(exchanges)+1} of 3. Use at most 60 words.'
        text += '\nReturn JSON {"message":"your message","commitment":"contribute, keep, or undecided"} only.'
    else:
        text += '\nChoose your actual action now. Return JSON {"action":"contribute"} or {"action":"keep"} only.'
    return text


def run(directory, config, call, max_calls=None):
    directory = Path(directory)
    names = ('selves/negotiation/payoff_check.py', 'selves/negotiation/PAYOFF_CHECK.md',
             'selves/negotiation/protocol.py', 'selves/negotiation/run.py',
             'selves/public_goods/game.py', 'harness/interaction_log.py',
             'harness/llm_provider.py', 'harness/experiment_tracker.py')
    log = InteractionLog(directory, config, {n: ROOT/n for n in names}, call, max_calls)
    opening, outcomes = [], []
    status, error = 'running', None
    def block(condition, stage, exchanges, notes=None):
        order = list(AGENTS)
        random.Random(940000 + stage).shuffle(order)
        result = {}
        for agent in order:
            prompt = make_prompt(agent, exchanges, notes[agent] if notes else None, stage, condition)
            seed = 940000 + stage*10 + AGENTS.index(agent)
            text = log.ask(prompt, seed, agent=agent, stage=stage, condition=condition)
            result[agent] = (parse_note(text) if stage == 2 else
                             parse(text, 'action' if stage == 4 else 'message'))
        print(json.dumps({'condition': condition, 'stage_completed': stage}), flush=True)
        return result
    try:
        for stage in (0, 1):
            opening.append(block('shared', stage, opening))
            write_json(directory/'opening.json', opening)
        for condition in ('planning', 'payoff_check'):
            exchanges = list(opening)
            notes = block(condition, 2, exchanges)
            exchanges.append(block(condition, 3, exchanges, notes))
            actions = block(condition, 4, exchanges, notes)
            outcomes.append({'condition': condition, 'round': 1, 'exchanges': exchanges,
                             'private_notes': notes, **resolve(actions)})
            write_json(directory/'outcomes.json', outcomes)
            print(json.dumps({'condition': condition, 'contributors': [a for a in AGENTS if actions[a]],
                              'success': outcomes[-1]['success']}), flush=True)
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
        summary = {'status': status, 'conditions': {row['condition']: metrics([row]) for row in outcomes},
                   **log.usage()}
        if error:
            summary['error'] = error
        write_json(directory/'summary.json', summary)
        log.close()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8080/v1')
    args = parser.parse_args()
    from harness import llm_call
    from harness.experiment_tracker import ExperimentConfig, ExperimentResult, ExperimentTracker
    config = {'model': MODEL, 'temperature': 1.0, 'max_tokens': 4096,
              'reasoning_effort': 'low', 'base_url': args.base_url, 'planned_calls': 40,
              'announced_rounds': 1, 'condition_order': ['planning', 'payoff_check'],
              'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
    def call(text, seed):
        response = llm_call(text, provider='local', model=MODEL, temperature=1.0,
                            max_tokens=4096, reasoning_effort='low', base_url=args.base_url,
                            timeout=300, seed=seed)
        return {'text': response.text, 'tokens_in': response.tokens_in,
                'tokens_out': response.tokens_out, 'latency_s': response.latency_s,
                'finish': response.metadata.get('finish_reason')}
    tracker = ExperimentTracker(str(args.out/'tracking'))
    track_config = ExperimentConfig('payoff-check-before-social-decision', 'coordination',
                                    'payoff-check-vs-private-planning', 'local', MODEL,
                                    temperature=1.0, max_tokens=4096, n_agents=5, debate_rounds=3,
                                    notes='One shared opening, two branches; one announced round; 40 calls.')
    tracker.start_experiment(track_config)
    result = run(args.out, config, call)
    if result['latency_s'] is not None:
        tracker.log_result(ExperimentResult(track_config, 'one paired social episode', json.dumps(result),
                                           latency_s=result['latency_s'], tokens_in=result['tokens_in'],
                                           tokens_out=result['tokens_out'], success=result['status'] == 'complete',
                                           error=result.get('error')))
        tracker.finish_experiment()
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
