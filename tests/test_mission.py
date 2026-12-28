"""Small offline checks for the full-episode paired comparison."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from relay.dual_gateway import propose
from relay.lookahead import Planner
from relay.scenarios import Trace, config
from relay.world import World
from s11_mission import METHODS, experiment, finish, local_step, shortlist, totals
from s11_recovery import probe, replay


class MissionTest(unittest.TestCase):
    def setUp(self):
        self.c = config()
        self.c["slots"] = 12
        self.c["planner"]["horizon"] = 4
        self.world = World(
            self.c, Trace(self.c, "S11", 300, True), online_kind="cfppo", balance=True
        )

    def test_recovery_uses_current_observation_only(self):
        # Geometry at first complete service loss on the development trace 807.
        c = config()
        trace = Trace(c, "S11", 807, True)
        w = World(c, trace, online_kind="cfppo", balance=True)
        self.assertEqual(probe(w), ([], {}))
        w.slot = 88
        w.x[3] = [16594.974747, -894.974747, 120]
        w.x[6] = [17153.553391, -1887.867966, 90]
        w.x[7] = [16441.421356, 1858.578644, 105]
        w.refresh()
        self.assertEqual(w.net.coverage, 0)
        trace.outage[w.slot :] = True
        moves, info = probe(w)
        self.assertEqual(w.slot, 88)
        self.assertEqual(info["one_step_max_coverage"], 0)
        self.assertEqual(len(moves), 3)
        for action in moves:
            self.assertEqual(np.count_nonzero(action), 1)
            self.assertTrue(np.array_equal(action, moves[0]))
        planner = Planner.for_executor(None, "A6-H1")
        records, used = replay((w, planner), [], moves, 0)
        self.assertEqual(used, 1)
        self.assertTrue(all(not any(json.loads(r["action"])) for r in records[1:]))
        self.assertEqual(w.slot, 88)
        w.outage = True
        self.assertEqual(probe(w), ([], {}))

    def test_recovery_skips_one_step_solution(self):
        w = self.world
        with (
            patch.object(w, "net", coverage=0),
            patch("s11_recovery.candidates", return_value=([None], np.ones((1, 6)))),
        ):
            moves, info = probe(w)
        self.assertFalse(moves)
        self.assertEqual(info["one_step_max_coverage"], 1)

    def test_distinct_pairs_prioritize_only_ties(self):
        def plan(chains, met=12):
            return {"proposal_chains": chains, "static_met_boats": met}

        a = plan([[1, 2], [3, 4]])
        swapped = plan([[3, 4], [1, 2]])
        b = plan([[1, 3], [2, 4]])
        lower = plan([[1, 4], [2, 3]], 11)
        pool = [a, swapped, b, lower]
        self.assertEqual(shortlist(pool, 2), [a, b])
        self.assertEqual(shortlist(pool, 3), [a, b, swapped])
        self.assertEqual(shortlist([a, swapped, lower], 2), [a, swapped])
        self.assertEqual(shortlist([a], 3), [a])
        self.assertEqual(shortlist([], 3), [])

    def test_pool_keeps_budget_and_order(self):
        args = {"span": 2, "keep": 2, "budget": 8}
        original, stats = propose(self.world, **args)
        pool, details = propose(self.world, return_pool=True, **args)
        self.assertEqual(stats, details)
        self.assertLessEqual(details["evaluated"], args["budget"])
        self.assertTrue(original)
        self.assertEqual(original, pool[: self.c["planner"]["candidates"]])

    def test_continuation_and_slot_accounting(self):
        w = self.world
        planner = Planner.for_executor(None, "A6-H1")
        prefix = [local_step(w, planner) for _ in range(3)]
        result, records = finish((w, planner), prefix, [])
        self.assertEqual(w.slot, 4)
        self.assertEqual(len(prefix), 3)
        baseline = prefix + [local_step(w, planner) for _ in range(9)]
        self.assertEqual(records, baseline)
        self.assertEqual(
            result["window_met"], sum(r["met"] for r in baseline[4:8]) * self.c["dt"]
        )
        for key, value in totals(baseline, self.c).items():
            self.assertEqual(result[key], value)
        with self.assertRaises(ValueError):
            totals(records[1:], self.c)

    def test_no_trigger_is_kept_in_all_arms(self):
        with (
            patch("s11_mission.overloaded", return_value=False),
            patch("s11_mission.propose") as search,
        ):
            rows, slots, report = experiment(self.c, None, 300)
            search.assert_not_called()
        self.assertFalse(report)
        self.assertEqual([r["branch"] for r in rows], list(METHODS))
        self.assertEqual(len(slots), len(METHODS) * self.c["slots"])
        for row in rows:
            self.assertEqual(row["arrival"], "no_window")
            self.assertIsNone(row["window_met"])
            self.assertEqual((row["delta_met"], row["delta_lost"]), (0, 0))

    def test_no_plans_after_trigger_uses_local(self):
        with (
            patch("s11_mission.overloaded", return_value=True),
            patch("s11_mission.propose", return_value=([], {"evaluated": 0})),
        ):
            rows, slots, _ = experiment(self.c, None, 300)
        for row in rows:
            self.assertEqual(row["trigger"], 1)
            self.assertEqual(row["arrival"], "no_candidate")
            self.assertEqual(row["trials"], 0)
            self.assertEqual(row["delta_energy_kj"], 0)
        self.assertEqual(len(slots), len(METHODS) * self.c["slots"])


if __name__ == "__main__":
    unittest.main()
