import unittest

import numpy as np

import full_baselines as f


class FullBaselineTest(unittest.TestCase):
    def test_matrix(self):
        jobs = f.matrix()
        self.assertEqual(len(set(map(f.label, jobs))), 630)
        self.assertEqual(
            sum(len(f.plan_keys()) + 5 + 3 * (s == 11) for _, _, _, s in jobs), 10080
        )
        self.assertEqual(set(f.WINDOWS), {30, 60, 120})

    def test_forecasts_have_no_hidden_motion(self):
        c = f.sim.config()
        ref = f.reference(c)
        w = f.ocean(c, 3101, "moving", 2, ref)
        w.slot = 36
        w.refresh()
        xyz = np.array(w.c["cochannel"]["xyz"])
        observed = [xyz - [0.0, 50.0, 0.0], xyz]
        frozen = f.forecast_world(w, observed, False)
        self.assertIsNone(frozen.source)
        trend = f.forecast_world(w, observed, True)
        self.assertTrue(np.array_equal(trend.source[2], [0.0, 50.0, 0.0]))
        self.assertEqual(w.source[2][1], 25)
        self.assertIsNone(f.forecast_world(w, [xyz], True).source)

    def test_equal_prefix(self):
        c = f.sim.config()
        ref = f.reference(c)
        worlds = [f.ocean(c, 3101, m, k, ref) for m, k in f.CASES]
        for w in worlds:
            w.slot = 30
            w.refresh()
            self.assertNotIn("cochannel", w.c)
            np.testing.assert_array_equal(w.boats, worlds[0].boats)
        for w in worlds:
            w.slot = 31
            w.refresh()
        np.testing.assert_allclose(worlds[1].net.air, worlds[2].net.air)
        self.assertNotIn("cochannel", c)

    def test_bootstrap_unit_and_partial(self):
        rows = []
        for seed in (3101, 3102):
            for s in f.TRAIN:
                for k in ("repeat", "ippo"):
                    r = {
                        "mode": "static",
                        "scale": 1,
                        "method": k,
                        "horizon": 0,
                        "train": s,
                        "seed": seed,
                    }
                    r.update(dict.fromkeys(f.METRICS, 1.0))
                    if k == "ippo":
                        r["met_pct"] += s
                    rows.append(r)
        full = next(r for r in f.summarize(rows) if r["method"] == "ippo")
        self.assertEqual(full["n"], 2)
        self.assertEqual(full["vs_repeat_met_pct"], 31)
        partial = next(r for r in f.summarize(rows[:-1]) if r["method"] == "ippo")
        self.assertEqual(partial["n"], 1)
        self.assertIsNone(partial["met_pct_lo"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            f.check(f.matrix()[0], [])
