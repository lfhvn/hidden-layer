import importlib
import json
import tempfile
import unittest
from pathlib import Path


class PayoffCheckTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('selves.negotiation.payoff_check'),
                             'The social payoff-check comparison is not implemented')
        self.m = importlib.import_module('selves.negotiation.payoff_check')

    def test_note_validation_and_word_limit(self):
        self.assertEqual(self.m.parse_note('{"note":"a b"}'), {'note': 'a b'})
        self.assertEqual(len(self.m.parse_note(json.dumps({'note': 'word ' * 61}))['note'].split()), 60)
        with self.assertRaises(ValueError): self.m.parse_note('{"note":4}')

    def test_stages_preserve_privacy_and_seal_current_messages(self):
        def call(prompt, seed):
            if 'Now write public exchange' in prompt:
                text = json.dumps({'message': 'PUBLIC-' + str(seed), 'commitment': 'keep'})
            elif 'Now prepare privately' in prompt:
                text = json.dumps({'note': 'PRIVATE-' + str(seed)})
            else:
                text = '{"action":"keep"}'
            return {'text': text, 'tokens_in': 1, 'tokens_out': 2, 'latency_s': .5, 'finish': 'stop'}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            result = self.m.run(p, {}, call)
            self.assertEqual(result['calls'], 40)
            self.assertEqual(result['latency_s'], 20)
            events = [json.loads(x) for x in (p/'events.jsonl').read_text().splitlines()]
            self.assertEqual(sum(e['condition'] == 'shared' for e in events), 10)
            for e in events:
                if e['stage'] == 0: self.assertNotIn('PUBLIC-', e['prompt'])
                if e['stage'] in (0,1,2): self.assertNotIn('PRIVATE-', e['prompt'])
                if e['stage'] in (3,4):
                    own = 940020 + 'ABCDE'.index(e['agent'])
                    self.assertIn('PRIVATE-' + str(own), e['prompt'])
                    for other in set('ABCDE') - {e['agent']}:
                        self.assertNotIn('PRIVATE-' + str(940020 + 'ABCDE'.index(other)), e['prompt'])
                if e['stage'] == 3:
                    for x in events:
                        if x['stage'] == 3:
                            self.assertNotIn('PUBLIC-' + str(x['seed']), e['prompt'])
            branches = json.loads((p/'outcomes.json').read_text())
            self.assertEqual(len(branches), 2)
            self.assertEqual(branches[0]['exchanges'][:2], branches[1]['exchanges'][:2])
            for row in result['conditions'].values():
                self.assertEqual(row['successful_rounds'], 0)
                self.assertEqual(row['total_earnings'], dict.fromkeys('ABCDE', 2))
                self.assertEqual(row['keep_pledges_kept'], 5)
            log = (p/'events.jsonl').read_bytes()
            def forbidden(*args): raise AssertionError('Replay must not invoke model')
            self.assertEqual(self.m.run(p, {}, forbidden, max_calls=0), result)
            self.assertEqual(log, (p/'events.jsonl').read_bytes())

    def test_pause_resume_and_fulfilled_contributions(self):
        def call(prompt, seed):
            if 'Now write public exchange' in prompt:
                text = '{"message":"I contribute","commitment":"contribute"}'
            elif 'Now prepare privately' in prompt:
                text = '{"note":"I contribute"}'
            else: text = '{"action":"contribute"}'
            return {'text': text, 'finish': 'stop', 'latency_s': 1, 'tokens_in': 1, 'tokens_out': 1}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertEqual(self.m.run(p, {}, call, max_calls=13)['status'], 'paused')
            result = self.m.run(p, {}, call)
            self.assertEqual(result['calls'], 40)
            self.assertEqual(result['status'], 'complete')
            for row in result['conditions'].values():
                self.assertEqual(row['contribute_pledges_kept'], 5)
                self.assertEqual(row['total_earnings'], dict.fromkeys('ABCDE', 4))

    def test_failure_or_interrupt_never_fabricates_completed_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.m.run(Path(tmp), {}, lambda *a: {'text': '', 'finish': 'length'})
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['calls'], 1)
            self.assertEqual(result['conditions'], {})
        with tempfile.TemporaryDirectory() as tmp:
            def interrupted(*args): raise KeyboardInterrupt()
            result = self.m.run(Path(tmp), {}, interrupted)
            self.assertEqual(result['status'], 'interrupted')
            self.assertEqual(result['conditions'], {})


if __name__ == '__main__':
    unittest.main()
