"""No checkpoint, service or recorded data needed."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from s11_multiscale import pool, predict, score, sim, windows


class TestMultiscale(unittest.TestCase):
    def test_horizons_and_service_alignment(self):
        rows = [{"lost": 0, "met": 1, "cost_j": 2} for _ in range(121)]
        rows[0]["met"] = 0
        rows[-1]["cost_j"] = 55
        z = windows(rows, 5)
        self.assertEqual([r["met"] for r in z], [50, 300, 600])
        self.assertEqual(z[-1]["energy"], 240)

    def test_late_gain_and_safety_veto(self):
        sample = windows([{"lost": 0, "met": 0, "cost_j": 0}] * 121, 5)
        base = {
            "stop": "complete",
            "scenarios": {"hold": sample, "calm": deepcopy(sample)},
        }
        candidate = deepcopy(base)
        candidate["scenarios"]["calm"][-1]["met"] = 100
        self.assertIsNone(score(base, candidate, "hold"))
        self.assertGreater(score(base, candidate, "multi")[1], 0)
        candidate["scenarios"]["hold"][0]["lost"] = 5
        self.assertIsNone(score(base, candidate, "multi"))
        self.assertIsNone(score(base, {"stop": "illegal_move"}, "multi"))

    def test_retention(self):
        a, b, c, d = [[[i, 2, 4]] for i in range(1, 5)]
        self.assertEqual(pool([a, b, c], [b, d, a], c), [c, b, d])
        self.assertEqual(pool([a, b, c], [], b), [b, a, c])
        self.assertEqual(pool([], [], []), [])

    def test_no_future_and_no_mutation(self):
        cfg = sim.config()
        trace = sim.Trace(cfg, "S11", 807, True)
        w = sim.World(cfg, trace, online_kind="cfppo", balance=True)
        w.slot = 88
        w.refresh()
        planner = sim.Planner.for_executor(None, "A6-H1")
        observed = []

        def step(u, p):
            observed.append((u.slot, float(u.wave)))
            return u.step(sim.np.zeros(u.n, int)) | {"lost": 0, "met": 0}

        with patch("s11_multiscale.sim.local_step", side_effect=step):
            first = predict((w, planner), [], 2)
            trace.wave[w.slot :] = 8
            trace.boats[w.slot :] *= 0.1
            trace.outage[w.slot :] = True
            self.assertEqual(first, predict((w, planner), [], 2))
        self.assertIn((148, 0.2), observed)
        self.assertIn((148, 0.6), observed)
        self.assertEqual(w.slot, 88)
        self.assertFalse(planner.pending)
        self.assertEqual(
            predict((w, planner), [[1, 1, 59]], 2)["stop"], "insufficient_time"
        )
