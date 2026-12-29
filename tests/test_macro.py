import unittest

import torch

import s11_macro as m


class MacroTests(unittest.TestCase):
    def setUp(self):
        self.heads = m.st.Heads(4)
        local = {"met_boat_s": 0, "lost_boat_s": 0, "mean_fill": 0.5, "energy_kj": 300}
        self.row = {
            "seed": 1001,
            "initial": [1.0, 0, 0.5, 1, 0.5, 0.2],
            "arrival": [1.0, 0, 0.5, 1, 0.5, 0.2],
            "names": ["local", "path"],
            "physical": 0,
            "forecast": [local, dict(local, met_boat_s=3600, lost_boat_s=5)],
        }

    def test_disjoint(self):
        all_seeds = [s for seeds in m.SPLITS.values() for s in seeds]
        self.assertEqual(len(all_seeds), len(set(all_seeds)))
        with self.assertRaises(ValueError):
            m.train([self.row])

    def test_loss_guard(self):
        options, beta = m.select(self.row, self.heads)
        self.assertTrue(0 < beta < 1)
        self.assertEqual(len(options), 15)
        self.assertTrue(all(index == 0 for _, _, index in options))

    def test_no_outcome_leakage(self):
        self.row["forecast"][1]["lost_boat_s"] = 0
        first = m.select(self.row, self.heads)
        self.assertEqual(first[0][2][2], 1)
        self.row["actual"] = [None, None]
        self.assertEqual(first, m.select(self.row, self.heads))

    def test_no_plan(self):
        for key in ("names", "forecast"):
            self.row[key].pop()
        self.assertTrue(
            all(index == 0 for _, _, index in m.select(self.row, self.heads)[0])
        )

    def test_gain_signs(self):
        a, b = self.row["forecast"]
        x = m.gains([dict(a, lost_boat_s=30), dict(b, energy_kj=299)], 3600)
        self.assertTrue(torch.all(x[0] == 0))
        self.assertTrue(torch.all(x[1] > 0))
