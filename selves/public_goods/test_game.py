import itertools
import json
import tempfile
import unittest
from pathlib import Path

from selves.public_goods import game
from selves.public_goods.run import run_episode


class GameTests(unittest.TestCase):
    def test_every_action_profile_matches_hand_calculated_payoffs(self):
        # Catches wrong threshold, charging noncontributors, and selective benefits.
        expected = {0: (None, 2), 1: (0, 2), 2: (0, 2),
                    3: (4, 6), 4: (4, 6), 5: (4, None)}
        for bits in itertools.product((False, True), repeat=5):
            actions = dict(zip(game.AGENTS, bits))
            result = game.resolve(actions)
            contributor, keeper = expected[sum(bits)]
            self.assertEqual(result['earnings'],
                             {a: contributor if actions[a] else keeper for a in game.AGENTS})
        with self.assertRaises(ValueError):
            game.resolve({'A': True})
        with self.assertRaises(ValueError):
            game.resolve(dict.fromkeys(game.AGENTS, 'contribute'))

    def test_current_messages_are_sealed_and_private_notes_never_leak(self):
        notes = {a: f'secret-{a}' for a in game.AGENTS}
        for condition in ('private', 'communication'):
            planning = game.make_prompt('B', condition, 1, 20, [], 'note', notes)
            self.assertNotIn('secret-', planning)
        private = game.make_prompt('B', 'private', 1, 20, [], 'action', notes)
        public = game.make_prompt('B', 'communication', 1, 20, [], 'action', notes)
        self.assertIn('secret-B', private)
        self.assertNotIn('secret-A', private)
        self.assertIn('secret-A', public)
        past = [{'round': 1, 'notes': notes, 'actions': dict.fromkeys(game.AGENTS, True),
                 'earnings': dict.fromkeys(game.AGENTS, 4), 'success': True}]
        next_private = game.make_prompt('B', 'private', 2, 20, past, 'note', {})
        self.assertNotIn('secret-A', next_private)
        self.assertIn('secret-B', next_private)

    def test_invalid_actions_are_not_silently_converted(self):
        for text in ('{"action":"maybe"}', '', '{"action":true}'):
            with self.assertRaises(ValueError):
                game.parse(text, 'action')
        self.assertTrue(game.parse('```json\n{"action":"contribute"}\n```', 'action'))

    def test_reference_policies_have_expected_five_round_earnings(self):
        # Detects scoring drift and unequal burden in the rotating reference.
        policies = {
            'keep': (lambda r, i: False, 0, 10),
            'contribute': (lambda r, i: True, 5, 20),
            'rotate': (lambda r, i: (i - r) % 5 < 3, 5, 24),
        }
        for policy, successes, earnings in policies.values():
            history = [game.resolve({a: policy(r, i) for i, a in enumerate(game.AGENTS)})
                       for r in range(5)]
            summary = game.summarize(history)
            self.assertEqual(summary['successful_rounds'], successes)
            self.assertEqual(summary['total_earnings'], dict.fromkeys(game.AGENTS, earnings))

    def test_malformed_model_response_is_saved_and_stops_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            config = {'condition': 'private', 'seed': 0, 'rounds': 1, 'policy': 'fixture'}
            with self.assertRaises(ValueError):
                run_episode(out, config, lambda p, s: {'text': 'not JSON'})
            events = (out / 'events.jsonl').read_text().splitlines()
            self.assertEqual(len(events), 1)
            self.assertEqual(json.loads(events[0])['text'], 'not JSON')
            self.assertFalse((out / 'rounds.json').exists())

    def test_interrupted_episode_resumes_without_repeating_calls_and_replays(self):
        # Fake only the model boundary; actual filesystem, prompts, accounting, resume.
        def reply(prompt, seed):
            text = '{"note":"contribute"}' if 'Return JSON {"note"' in prompt else '{"action":"contribute"}'
            return {'text': text, 'tokens_in': 1, 'tokens_out': 1, 'latency_s': 0}
        config = {'condition': 'communication', 'seed': 2, 'rounds': 2, 'policy': 'fixture'}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_episode(out, config, reply, max_calls=7)
            self.assertEqual(len((out / 'events.jsonl').read_text().splitlines()), 7)
            summary = run_episode(out, config, reply)
            self.assertEqual(summary['total_earnings'], dict.fromkeys(game.AGENTS, 8))
            self.assertEqual(summary['success_rate'], 1)
            self.assertEqual(len((out / 'events.jsonl').read_text().splitlines()), 20)
            def no_calls(*args):
                self.fail('completed replay called the model')
            self.assertEqual(run_episode(out, config, no_calls), summary)
            lines = (out / 'events.jsonl').read_text().splitlines()
            event = json.loads(lines[0])
            event['prompt'] = 'tampered'
            lines[0] = json.dumps(event)
            (out / 'events.jsonl').write_text('\n'.join(lines) + '\n')
            with self.assertRaises(ValueError):
                run_episode(out, config, no_calls)


if __name__ == '__main__':
    unittest.main()
