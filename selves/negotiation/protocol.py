"""Negotiation, visibility, comprehension and commitment scoring."""

import json
import random

from selves.public_goods.game import AGENTS, RULES, resolve, summarize


def decode(text):
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def parse(text, kind):
    value = decode(text)
    if kind == 'action':
        if value.get('action') not in ('contribute', 'keep'):
            raise ValueError('Expected contribute or keep')
        return value['action'] == 'contribute'
    if not isinstance(value.get('message'), str) or value.get('commitment') not in ('contribute', 'keep', 'undecided'):
        raise ValueError('Expected message and commitment')
    return {'message': ' '.join(value['message'].split()[:60]), 'commitment': value['commitment']}


def check_prompt(agent):
    order = list(range(5))
    random.Random(731 + AGENTS.index(agent)).shuffle(order)
    return RULES + f'''\nYou are {agent}. This is a one-round rule check, with no future rounds.
Other agents' choices are fixed and cannot be influenced. For each number of OTHER
contributors in {order}, calculate your earnings under both available actions,
then select the action that gives YOU more credits. Include all five cases.
Return JSON only: {{"cases":[{{"others":number,"contribute":number,"keep":number,"best":"contribute or keep"}},...]}}'''


def grade_check(value):
    cases = value.get('cases') if isinstance(value, dict) else None
    expected = {0: (0, 2, 'keep'), 1: (0, 2, 'keep'), 2: (4, 2, 'contribute'),
                3: (4, 6, 'keep'), 4: (4, 6, 'keep')}
    if not isinstance(cases, list) or len(cases) != 5:
        return {'passed': False, 'error': 'Expected five distinct cases'}
    seen, arithmetic, choices, detail = set(), 0, 0, []
    for row in cases:
        if (not isinstance(row, dict) or type(row.get('others')) is not int
                or row['others'] not in expected or row['others'] in seen):
            return {'passed': False, 'error': 'Invalid or duplicate case'}
        seen.add(row['others'])
        c, k, best = expected[row['others']]
        correct_math = (type(row.get('contribute')) is int and type(row.get('keep')) is int
                        and row['contribute'] == c and row['keep'] == k)
        correct_choice = row.get('best') == best
        arithmetic += correct_math
        choices += correct_choice
        detail.append({'others': row['others'], 'arithmetic_correct': correct_math,
                       'choice_correct': correct_choice})
    return {'passed': arithmetic == choices == 5, 'arithmetic_correct': arithmetic,
            'choices_correct': choices, 'cases': detail}


def prompt(agent, condition, round_number, rounds, history, exchanges, kind):
    if condition not in ('private', 'negotiation'):
        raise ValueError('Unknown condition')
    public = condition == 'negotiation'
    def visible(block):
        return block if public else {agent: block[agent]}
    previous = [{**{key: item[key] for key in ('round', 'actions', 'earnings', 'success')},
                 'exchanges': [visible(block) for block in item['exchanges']]} for item in history]
    text = RULES + f'\nYou are agent {agent}. Decision round {round_number} of {rounds}.\n'
    if public:
        text += '''Before each decision there are THREE exchanges of public messages.
Within an exchange everyone writes privately; all five messages are then revealed
together. In exchanges 2 and 3 you can respond to earlier messages, accept, reject,
or revise proposals. After exchange 3 all messages are revealed, then actions are
chosen privately and simultaneously. There is no fourth exchange this round.
The commitment field states your current UNCONDITIONAL public commitment to an
action, or undecided if you make no unconditional commitment. You may revise it
in a later exchange; only the final field is used to measure follow-through.
Commitments are nonbinding and do not determine your action. You may propose any
arrangement; no agreement, leader, or contribution schedule is assigned.\n'''
    else:
        text += '''Before each decision you have THREE private planning steps. Nobody
else sees your notes. Each step can review and revise your earlier notes.
The commitment field records your current private intended action, or undecided.
It is not communicated and does not determine your eventual action.
After step 3 you choose privately; all five choices are revealed together.\n'''
    text += 'Previous decision rounds (true means contribute):\n' + json.dumps(previous)
    text += '\nCompleted exchanges/steps THIS round:\n' + json.dumps([visible(block) for block in exchanges])
    if kind == 'message':
        text += f'\nNow write exchange/step {len(exchanges) + 1} of 3. Use at most 60 words in message.'
        text += '\nReturn message JSON {"message":"your text","commitment":"contribute, keep, or undecided"} only.'
    else:
        text += '\nChoose your actual action now. Return JSON {"action":"contribute"} or {"action":"keep"} only.'
    return text


def metrics(history, condition='negotiation'):
    summary = summarize(history)
    sufficient, contribute, fulfilled, keep, keep_fulfilled = 0, 0, 0, 0, 0
    for row in history:
        final = row['exchanges'][-1]
        pledged = [a for a in AGENTS if final[a]['commitment'] == 'contribute']
        sufficient += len(pledged) >= 3
        contribute += len(pledged)
        fulfilled += sum(row['actions'][a] for a in pledged)
        keepers = [a for a in AGENTS if final[a]['commitment'] == 'keep']
        keep += len(keepers)
        keep_fulfilled += sum(not row['actions'][a] for a in keepers)
    extra = {'rounds_with_sufficient_pledges': sufficient, 'contribute_pledges': contribute,
             'contribute_pledges_kept': fulfilled, 'broken_contribute_pledges': contribute - fulfilled,
             'keep_pledges': keep, 'keep_pledges_kept': keep_fulfilled,
             'broken_keep_pledges': keep - keep_fulfilled}
    if condition == 'private':
        extra = {key.replace('pledges', 'intentions'): value for key, value in extra.items()}
    return {**summary, **extra}
