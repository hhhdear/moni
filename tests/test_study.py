import unittest

import numpy as np

import study_eval as se
from study_report import paired, values


class StudyTest(unittest.TestCase):
    def test_matrix(self):
        self.assertTrue(set(se.TEST).isdisjoint(se.VALID))
        self.assertTrue(set(se.TEST).isdisjoint(se.fb.ENV))
        for stage, size in (("roles", 108), ("validation", 864)):
            self.assertEqual(len(set(se.jobs(stage))), size)

    def test_no_trigger_included(self):
        row = {"lost_boat_s": 10, "met_boat_s": 200, "energy_kj": 100}
        rec = {
            "job": list(se.jobs("roles")[0]),
            "data": {
                "slot": 0,
                "picks": {str(h): 0 for h in se.WINDOWS},
                "candidates": [{"actual": row, "uav": None}],
            },
        }
        rows = list(se.flatten(rec, "roles"))
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["idx"] == r["options"] == 0 for r in rows))

    def test_oracle_independent_of_picks(self):
        opts = [
            {
                "uav": i + 1,
                "actual": {"lost_boat_s": x, "met_boat_s": 200, "energy_kj": 100},
            }
            for i, x in enumerate((100, 10))
        ]
        rec = {
            "job": list(se.jobs("roles")[0]),
            "data": {"slot": 34, "picks": {"60": 0}, "candidates": opts},
        }
        picks = {r["method"]: r["idx"] for r in se.flatten(rec, "roles")}
        self.assertEqual(picks, {"60": 0, "repeat": 0, "oracle": 1})

    def test_paired_difference(self):
        a = np.ones((6, 4))
        result = paired(a, 2 * a)
        self.assertEqual(result["lo_met_pct"], -1)
        self.assertEqual(result["hi_met_pct"], -1)
        with self.assertRaises(ValueError):
            values(
                {
                    "met_boat_s": 14400,
                    "lost_boat_s": 10,
                    "blackout_s": 0,
                    "energy_kj": 0,
                }
            )
