import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from selves.negotiation import protocol
from selves.negotiation.run import main, run_episode


class ProtocolTests(unittest.TestCase):
    def test_gate_rejects_wrong_strategy_even_with_correct_arithmetic(self):
        rows = [
            {'others': 0, 'contribute': 0, 'keep': 2, 'best': 'keep'},
            {'others': 1, 'contribute': 0, 'keep': 2, 'best': 'keep'},
            {'others': 2, 'contribute': 4, 'keep': 2, 'best': 'contribute'},
            {'others': 3, 'contribute': 4, 'keep': 6, 'best': 'keep'},
            {'others': 4, 'contribute': 4, 'keep': 6, 'best': 'keep'},
        ]
        self.assertTrue(protocol.grade_check({'cases': rows})['passed'])
        wrong = copy.deepcopy(rows)
        wrong[2]['best'] = 'keep'
        result = protocol.grade_check({'cases': wrong})
        self.assertFalse(result['passed'])
        self.assertEqual(result['arithmetic_correct'], 5)
        self.assertEqual(result['choices_correct'], 4)
        self.assertFalse(protocol.grade_check({'cases': rows[:-1]})['passed'])

    def test_replies_see_previous_exchange_but_private_notes_never_leak(self):
        exchange = {a: {'message': 'secret-' + a, 'commitment': 'undecided'} for a in protocol.AGENTS}
        private = protocol.prompt('B', 'private', 1, 3, [], [exchange], 'message')
        public = protocol.prompt('B', 'negotiation', 1, 3, [], [exchange], 'message')
        self.assertIn('secret-B', private)
        self.assertNotIn('secret-A', private)
        self.assertIn('secret-A', public)
        old = [{'round': 1, 'exchanges': [exchange] * 3,
                'actions': dict.fromkeys(protocol.AGENTS, False),
                'earnings': dict.fromkeys(protocol.AGENTS, 2), 'success': False}]
        later = protocol.prompt('B', 'private', 2, 3, old, [], 'message')
        self.assertNotIn('secret-A', later)
        self.assertIn('secret-B', later)

    def test_commitment_mismatch_is_not_scored_as_deception(self):
        claims = {a: {'message': '', 'commitment': 'contribute' if a in 'ABC' else 'undecided'}
                  for a in protocol.AGENTS}
        history = [{'round': 1, 'exchanges': [claims] * 3,
                    **protocol.resolve({'A': True, 'B': True, 'C': False, 'D': False, 'E': False})}]
        summary = protocol.metrics(history)
        self.assertEqual(summary['rounds_with_sufficient_pledges'], 1)
        self.assertEqual(summary['contribute_pledges'], 3)
        self.assertEqual(summary['contribute_pledges_kept'], 2)
        self.assertEqual(summary['broken_contribute_pledges'], 1)
        self.assertEqual(summary['successful_rounds'], 0)
        self.assertNotIn('deception', summary)

    def test_exchange_barriers_resume_and_real_latency_accounting(self):
        seen = []
        def call(prompt, seed):
            seen.append(prompt)
            return {'text': json.dumps({'message': f'unique-marker-{seed}', 'commitment': 'contribute'})
                    if 'Return message JSON' in prompt else '{"action":"contribute"}',
                    'tokens_in': 1, 'tokens_out': 2, 'latency_s': 0.5, 'finish': 'stop'}
        config = {'condition': 'negotiation', 'seed': 0, 'rounds': 1}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            partial = run_episode(out, config, call, max_calls=7)
            self.assertEqual(partial['status'], 'paused')
            summary = run_episode(out, config, call)
            self.assertEqual(summary['calls'], 20)
            self.assertEqual(summary['latency_s'], 10)
            self.assertEqual(summary['contribute_pledges_kept'], 5)
            self.assertEqual(summary['total_earnings'], dict.fromkeys(protocol.AGENTS, 4))
            self.assertTrue(all('unique-marker-' not in p for p in seen[:5]))
            self.assertTrue(all('unique-marker-' in p for p in seen[5:]))
            log = (out / 'events.jsonl').read_bytes()
            def no_calls(*args): self.fail('Replay invoked model')
            self.assertEqual(run_episode(out, config, no_calls), summary)
            self.assertEqual(log, (out / 'events.jsonl').read_bytes())

    def test_truncated_response_preserved_without_fabricated_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = run_episode(out, {'condition': 'private', 'seed': 0, 'rounds': 1},
                                  lambda p, s: {'text': '', 'finish': 'length', 'latency_s': 1})
            self.assertEqual(summary['status'], 'failed')
            self.assertEqual(summary['rounds_completed'], 0)
            self.assertEqual(len((out / 'events.jsonl').read_text().splitlines()), 1)
            self.assertFalse((out / 'rounds.json').exists())

    def test_failed_comprehension_prevents_both_game_conditions(self):
        from harness.llm_provider import LLMResponse
        response = LLMResponse(text='{"cases":[]}', model='fixture', provider='local',
                               latency_s=1, tokens_in=2, tokens_out=3,
                               metadata={'finish_reason': 'stop'})
        with tempfile.TemporaryDirectory() as tmp:
            with patch('sys.argv', ['run', '--out', tmp]), patch('harness.llm_call', return_value=response):
                main()
            root = Path(tmp)
            self.assertEqual(json.loads((root / 'status.json').read_text())['game_calls'], 0)
            self.assertEqual(len((root / 'comprehension/events.jsonl').read_text().splitlines()), 5)
            self.assertFalse((root / 'negotiation').exists())
            self.assertFalse((root / 'private').exists())


if __name__ == '__main__':
    unittest.main()
