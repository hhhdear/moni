import unittest

from s11_batch_report import ceilings, contrasts, summarize


class BatchReportTest(unittest.TestCase):
    def rows(self):
        return [
            {
                "seed": seed,
                "policy": policy,
                "choice": policy,
                "utility": gain,
                "met_pct": gain,
                "lost_boat_s": 0,
                "blackout_s": 0,
                "energy_kj": 1,
                "tokens": 0,
                "calls": 0,
            }
            for seed in (1, 2)
            for policy, gain in zip(
                ("physical", "local", "low", "high", "max"),
                (4, 3, 2, seed + 2, 1),
                strict=True,
            )
        ]

    def test_separate_ceilings(self):
        r = self.rows()
        r[2]["utility"] = 5
        d = ceilings(r)
        self.assertEqual([v["with_physical"] for v in d], [5, 4, 4, 4])
        self.assertEqual([v["potential_over_physical"] for v in d], [1, 0, 0, 0])

    def test_paired_comparison(self):
        r = contrasts(self.rows(), [("physical", "high")])[0]
        self.assertEqual(r["mean_a_minus_b"], 0.5)
        self.assertEqual((r["lower"], r["upper"]), (0, 1))
        self.assertEqual((r["higher"], r["equal"], r["lower_count"]), (1, 1, 0))

    def test_missing_tokens(self):
        rows = self.rows()
        rows[0]["tokens"] = None
        result = {r["policy"]: r for r in summarize(rows)}
        self.assertIsNone(result["physical"]["tokens"])
        self.assertEqual(result["low"]["tokens"], 0)
