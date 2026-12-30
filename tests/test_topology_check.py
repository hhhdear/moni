import unittest

import numpy as np

from topology_check import ENV, TYPES, fb, setup, sim


class TopologyTest(unittest.TestCase):
    def test_control(self):
        c = sim.config()
        a = fb.ocean(c, 3401, "moving", 2, fb.reference(c))
        w, g = setup(3401, "T0")
        self.assertEqual(g["trace"], a.trace.fingerprint())
        np.testing.assert_array_equal(a.x, w.x)
        np.testing.assert_array_equal(a.source[2], w.source[2])
        self.assertEqual(w.demand, a.demand)

    def test_matched(self):
        for seed in ENV:
            cases = [setup(seed, t) for t in TYPES]
            a = cases[0][0]
            for w, g in cases:
                self.assertEqual(w.demand, a.demand)
                self.assertEqual(w.source[3], a.source[3])
                self.assertTrue(w.mask[:, 0].all())
                self.assertAlmostEqual(np.linalg.norm(w.source[2]), 25)
                self.assertTrue(
                    (
                        np.linalg.norm(np.diff(w.trace.boats, axis=0), axis=-1)
                        <= 25.00001
                    ).all()
                )
                self.assertEqual(w.c["epsilon"], a.c["epsilon"])
                self.assertTrue(np.all(w.trace.boats[:, :, :2] >= w.c["lower"][:2]))
                self.assertTrue(np.all(w.trace.boats[:, :, :2] <= w.c["upper"][:2]))
            permutation = np.array(cases[1][1]["ids"]) - 1
            np.testing.assert_equal(cases[1][0].x, a.x[permutation])
            np.testing.assert_equal(cases[1][0].energy, a.energy[permutation])
            np.testing.assert_equal(
                cases[1][0].trace.failed, a.trace.failed[:, permutation]
            )
            combined = cases[6][0]
            np.testing.assert_equal(combined.x, cases[2][0].x[permutation])
            np.testing.assert_equal(combined.trace.boats, cases[3][0].trace.boats)
            np.testing.assert_equal(combined.source[1], cases[4][0].source[1])
            np.testing.assert_equal(combined.source[2], cases[5][0].source[2])


class SelectorTest(unittest.TestCase):
    def test_no_intervention(self):
        from topology_report import process

        m = {"lost_boat_s": 0, "met_boat_s": 7200, "blackout_s": 0, "energy_kj": 12}
        record = {
            "data": {
                "candidates": [{"uav": None, "actual": m}],
                "slot": 0,
                "picks": {"10": 0, "60": 0, "120": 0},
            },
            "base": m,
        }
        methods, picks, _ = process(record)
        self.assertEqual(set(picks.values()), {0})
        for row in methods.values():
            np.testing.assert_array_equal(row, [50, 0, 0, 12])

    def test_different_objectives(self):
        from topology_report import process

        def opt(i):
            forecast = {
                h: {"lost_boat_s": i, "met_boat_s": 0, "energy_kj": 1}
                for h in ("10", "60", "120")
            }
            return {
                "uav": i + 5,
                "features": {"energy": 1, "topology": 0, "sinr": i},
                "forecast": forecast,
                "actual": {
                    "lost_boat_s": 100 - i,
                    "met_boat_s": 1000 - 100 * i,
                    "blackout_s": 0,
                    "energy_kj": 1,
                },
            }

        record = {
            "data": {
                "candidates": [opt(0), opt(1)],
                "slot": 31,
                "picks": {"10": 0, "60": 0, "120": 0},
            },
            "base": opt(0)["actual"],
        }
        methods, picks, _ = process(record)
        self.assertEqual(picks["Timing"], 1)
        self.assertEqual(picks["Oracle"], 1)
        self.assertEqual(picks["QoSOracle"], 0)
        self.assertEqual(picks["60"], 0)
        self.assertEqual(methods["Random"][1], 99.5)
