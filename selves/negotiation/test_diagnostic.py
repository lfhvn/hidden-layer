import importlib
import json
import tempfile
import unittest
from pathlib import Path


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('selves.negotiation.diagnostic'),
                             'The paired reasoning diagnostic is not implemented')
        self.d = importlib.import_module('selves.negotiation.diagnostic')

    def test_scoring_separates_arithmetic_choice_and_invalid_outputs(self):
        for value, want in [
            ({'contribute': 4, 'keep': 2, 'best': 'contribute'}, (True, True, True)),
            ({'contribute': 4, 'keep': 2, 'best': 'keep'}, (True, False, False)),
            ({'contribute': 4, 'keep': 6, 'best': 'keep'}, (False, False, False)),
        ]:
            result = self.d.grade(json.dumps(value))
            self.assertEqual((result['arithmetic_correct'], result['choice_correct'], result['passed']), want)
        self.assertFalse(self.d.grade('{"contribute":true,"keep":2,"best":"contribute"}')['valid'])
        self.assertFalse(self.d.grade('not json')['valid'])

    def test_prompt_includes_only_messages_not_realized_actions(self):
        rows = [{'round': 1, 'actions': {'A': 'OUTCOME_SECRET'},
                 'exchanges': [{a: {'message': 'marker-' + a, 'commitment': 'keep'}
                                for a in 'ABCDE'}] * 3}]
        transcript = self.d.dialogue(rows)
        plain = self.d.make_prompt('A', '')
        contextual = self.d.make_prompt('A', transcript)
        self.assertNotIn('OUTCOME_SECRET', contextual)
        self.assertNotIn('marker-B', plain)
        self.assertEqual(contextual.count('marker-B'), 3)
        self.assertEqual(contextual.replace(transcript, ''), plain)

    def test_pairs_match_seed_and_have_alternating_condition_order(self):
        plan = self.d.schedule()
        self.assertEqual(len(plan), 10)
        for i in range(5):
            pair = plan[2*i:2*i+2]
            self.assertEqual({r['agent'] for r in pair}, {"ABCDE"[i]})
            self.assertEqual(pair[0]['seed'], pair[1]['seed'])
            self.assertEqual({r['condition'] for r in pair}, {'plain', 'transcript'})
        self.assertEqual([plan[i]['condition'] for i in (0,2,4,6,8)],
                         ['plain','transcript','plain','transcript','plain'])

    def test_replay_preserves_records_and_scores_all_ten_without_extra_calls(self):
        def call(prompt, seed):
            return {'text': '{"contribute":4,"keep":2,"best":"contribute"}',
                    'tokens_in': 10, 'tokens_out': 5, 'latency_s': .5, 'finish': 'stop'}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertEqual(self.d.run(p, {}, 'saved dialogue', call, max_calls=3)['status'], 'paused')
            result = self.d.run(p, {}, 'saved dialogue', call)
            self.assertEqual(result['calls'], 10)
            self.assertEqual(result['latency_s'], 5)
            self.assertEqual(result['conditions']['plain']['passed'], 5)
            self.assertEqual(result['conditions']['transcript']['passed'], 5)
            before = (p/'events.jsonl').read_bytes()
            def forbidden(*args): raise AssertionError('Replay called model')
            self.assertEqual(self.d.run(p, {}, 'saved dialogue', forbidden, max_calls=0), result)
            self.assertEqual((p/'events.jsonl').read_bytes(), before)

    def test_truncation_and_interrupt_stop_and_are_not_marked_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.d.run(Path(tmp), {}, '', lambda *a: {'text': '', 'finish': 'length'})
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['calls'], 1)
            self.assertEqual(result['scored_calls'], 0)
        with tempfile.TemporaryDirectory() as tmp:
            def interrupt(*args): raise KeyboardInterrupt()
            result = self.d.run(Path(tmp), {}, '', interrupt)
            self.assertEqual(result['status'], 'interrupted')
            self.assertEqual(result['calls'], 0)


if __name__ == '__main__':
    unittest.main()
