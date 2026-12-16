import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from selves.commons.world import actor, advance, alive, baseline, initial, parse


class WorldTests(unittest.TestCase):
    def test_consequences_and_inheritance(self):
        state = initial(0, 3)
        parent = actor(state)
        after, outcome = advance(state, {"action": "fork", "note": "Remember p0"})
        child = outcome["child"]
        self.assertEqual(after["agents"][parent]["energy"], 0)
        self.assertNotIn(parent, alive(after))
        self.assertEqual(after["agents"][child]["energy"], 2)
        self.assertEqual(after["agents"][child]["note"], "Remember p0")
        self.assertNotIn(child, after["queue"])
        self.assertEqual(state["agents"][parent]["energy"], 4)

    def test_harvest_rescues_zero_and_depletion_is_real(self):
        state = initial(0, 3)
        who = actor(state)
        state["agents"][who]["energy"] = 1
        state["patches"]["p0"] = 3
        after, outcome = advance(state, {"action": "harvest", "patch": "p0", "amount": 3})
        self.assertFalse(outcome["died"])
        self.assertEqual(after["agents"][who]["energy"], 3)
        while after["round"] == 0:
            after, _ = advance(after, {"action": "rest"})
        self.assertEqual(after["patches"]["p0"], 0)
        self.assertEqual(after["patches"]["p1"], 8)

    def test_transfer_conserves_energy_except_upkeep(self):
        state = initial(0, 3)
        who = actor(state)
        target = next(a for a in alive(state) if a != who)
        after, outcome = advance(state, {"action": "give", "target": target, "amount": 3})
        self.assertTrue(outcome["died"])
        self.assertEqual(sum(a["energy"] for a in after["agents"].values()), 15)
        self.assertEqual(after["agents"][target]["energy"], 7)

    def test_invalid_does_not_create_resources(self):
        state = initial(0, 3)
        for decision in ({"action": "harvest", "patch": "p0", "amount": -2},
                         {"action": "give", "target": "a99", "amount": 3},
                         {"action": "give", "target": [], "amount": 3},
                         {"action": "harvest", "patch": [], "amount": 3},
                         {"action": "harvest", "patch": "p0", "amount": True},
                         parse("a non-JSON answer")):
            after, outcome = advance(state, decision)
            self.assertFalse(outcome["valid"])
            self.assertEqual(after["patches"], state["patches"])
            self.assertEqual(after["agents"][actor(state)]["energy"], 3)

    def test_random_worlds_conserve_energy_and_replay(self):
        for seed in range(50):
            state = initial(seed, 12)
            replay = copy.deepcopy(state)
            while actor(state) is not None:
                decision = baseline(state, "random")
                after, outcome = advance(state, decision)
                replay, replay_outcome = advance(replay, decision)
                self.assertEqual(after, replay)
                self.assertEqual(outcome, replay_outcome)
                self.assertTrue(outcome["valid"])
                energy_before = sum(a["energy"] for a in state["agents"].values())
                energy_after = sum(a["energy"] for a in after["agents"].values())
                change = -1
                if outcome["action"] == "harvest":
                    change += outcome["amount"]
                if "child" in outcome:
                    change -= 1
                self.assertEqual(energy_after - energy_before, change)
                self.assertLessEqual(len(alive(after)), 8)
                self.assertTrue(all(0 <= n <= 8 for n in after["patches"].values()))
                state = after

    def test_runner_resume_preserves_completed_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, "-m", "selves.commons.run", "--policy", "conservative",
                       "--rounds", "2", "--out", tmp]
            subprocess.run(command + ["--max-turns", "3"], check=True, capture_output=True)
            log = Path(tmp) / "seed-0" / "events.jsonl"
            prefix = log.read_bytes()
            self.assertEqual(len(prefix.splitlines()), 3)
            subprocess.run(command, check=True, capture_output=True)
            complete = log.read_bytes()
            self.assertTrue(complete.startswith(prefix))
            self.assertEqual(len(complete.splitlines()), 8)
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(log.read_bytes(), complete)
            summary = json.loads(log.with_name("summary.json").read_text())
            self.assertTrue(summary["complete"])


if __name__ == "__main__":
    unittest.main()
