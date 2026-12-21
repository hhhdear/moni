import unittest

import numpy as np

from relay.experiment import episode, metrics
from relay.radio import network, reach
from relay.scenarios import Trace, config
from relay.world import World, safe_mask
from simulate import link


class TestWorld(unittest.TestCase):
    def setUp(self):
        self.c = config()
        self.trace = Trace(self.c, "S0", 0)
        self.w = World(self.c, self.trace)

    def test_crosscheck_scalar(self):
        w = self.w
        for i, pos in enumerate(w.x):
            self.assertAlmostEqual(
                link(pos, self.c["ships"][0], self.c, w.wave)[0], w.net.ship[i, 0], places=8
            )
        for i, j in enumerate(w.net.owner):
            self.assertAlmostEqual(
                link(w.boats[i], w.x[j], self.c, w.wave, True)[1], w.net.rates[i], places=5
            )
        self.assertTrue((w.net.bottleneck <= w.net.rates).all())

    def test_single_failure(self):
        w = self.w
        np.testing.assert_equal(w.net.removed, np.ones(8))
        self.trace.wave[:] = 0.6
        w.refresh()
        self.assertEqual(w.net.coverage, 1)
        np.testing.assert_equal(w.net.hops, [1, 2, 3, 4, 3, 4, 5, 5])
        np.testing.assert_equal(w.net.impact, [1, 1, 0, 0, 0, 0, 0, 0])
        w.energy[0] = self.c["critical"]
        w.refresh()
        self.assertEqual(w.net.coverage, 0)
        self.assertEqual(w.mask[0].sum(), 1)
        w.x[4] = [4300, -1000, 120]
        w.refresh()
        self.assertEqual(w.net.coverage, 1)

    def test_routing_and_no_dead_cycles(self):
        h = reach(
            np.array([[0, 5], [0, 0], [0, 0]]),
            np.array([[0, 0, 0], [8, 0, 9], [0, 9, 0]]),
            np.ones(3, bool),
            4,
        )
        np.testing.assert_equal(h, [1, 2, 3])
        h = reach(np.zeros((3, 1)), np.ones((3, 3)), np.ones(3, bool), 0.9)
        self.assertFalse(h.any())
        w = self.w
        for i in range(8):
            if w.net.hops[i] > 1:
                self.assertEqual(w.net.hops[w.net.parent[i]], w.net.hops[i] - 1)
        self.assertAlmostEqual(w.net.rates.sum(), w.net.direct.sum(), places=4)
        self.assertAlmostEqual(
            w.net.relay.sum(), np.dot(w.net.rates, w.net.hops[w.net.owner] - 1), places=4
        )

    def test_recompute_all_removals(self):
        w = self.w
        for j in range(w.n):
            alive = w.alive.copy()
            alive[j] = False
            alt = network(w.x, w.boats, w.wave, self.c, alive, w.life)
            self.assertEqual(alt.coverage, w.net.removed[j])

    def test_masks_and_segment_spacing(self):
        x = np.array([[100, 0, 60], [300, 0, 60]], float)
        m = safe_mask(x, self.w.moves, self.c)
        self.assertFalse(m[0, 1] or m[1, 2] or m[0, 10])
        for a in self.w.moves[m[0]]:
            for b in self.w.moves[m[1]]:
                d = x[0] - x[1]
                v = a - b
                t = np.clip(-d @ v / max(v @ v, 1e-8), 0, 1)
                self.assertGreaterEqual(np.linalg.norm(d + t * v), self.c["safe"] - 1e-7)

    def test_energy_and_timing(self):
        w = self.w
        action = np.zeros(8, int)
        action[2] = 5
        action[3] = 9
        row = w.step(action)
        self.assertAlmostEqual(row["used_j"][2], 812.5)
        self.assertAlmostEqual(row["used_j"][3], 761.5)
        self.assertAlmostEqual(
            row["objective"], 1 + 0.01 * row["mbps"] + 0.25 - 10 * row["cost_j"] / 8 / 210000
        )
        np.testing.assert_allclose(w.energy, row["energy_j"] - row["used_j"])
        self.assertAlmostEqual(np.linalg.norm(w.x[2] - row["uav"][2]), 100)

    def test_trace_reproducible(self):
        for name in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]:
            a = Trace(self.c, name, 2026, True)
            b = Trace(self.c, name, 2026, True)
            np.testing.assert_equal(a.boats, b.boats)
            np.testing.assert_equal(a.wave, b.wave)
        six = Trace(self.c, "S6", 1)
        self.assertEqual(six.energy[0], 126000)
        np.testing.assert_equal(six.wave[[69, 70, 169, 170]], [0.2, 0.6, 0.6, 0.2])
        self.assertEqual(np.diff(six.boats[:, 7, 1])[100], 25)

    def test_service_failure_and_censoring(self):
        for name, fail, lost in [("S3", 700, 6000), ("S4", 600, 7200)]:
            rows, events = episode(self.c, Trace(self.c, name, 1), "hover")
            s = metrics(rows, events, self.c)
            self.assertEqual(s["u1_failure_s"], fail)
            self.assertEqual(s["loss_boat_seconds"], lost)
            self.assertTrue(s["recovery_censored"])
            self.assertIsNone(s["recovery_s"])
            self.assertEqual(s["lifetime_s"], fail)
            self.assertFalse(s["handover"])
        rows, events = episode(self.c, self.trace, "hover")
        self.assertIsNone(metrics(rows, events, self.c)["first_failure_s"])
