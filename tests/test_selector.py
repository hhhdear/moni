"""Policy fitting and isolation without any model calls."""

import unittest
from copy import deepcopy

from s11_selector import ARMS, evaluate, fit, predict, utility


def example(x):
    group = {"x": {"blackout": x}}
    for arm in (*ARMS, "physical"):
        winner = "high" if x else "low"
        group[arm] = {
            "event": "blackout" if x else "overload",
            "met_boat_s": 14400 if arm == winner else 0,
            "lost_boat_s": 0,
            "mean_fill": 0,
            "calls": int(arm in ("low", "high")),
            "tokens": "",
            "energy_kj": 20,
            "blackout_s": 0,
        }
    return group


class TestSelection(unittest.TestCase):
    def test_split_and_min_leaf(self):
        a, b = example(0), example(1)
        self.assertIsNone(fit([a, a, a, b], ARMS)["feature"])
        rule = fit([a, a, b, b], ARMS)
        self.assertEqual(predict(rule, a["x"]), "low")
        self.assertEqual(predict(rule, b["x"]), "high")
        self.assertEqual(utility(a["low"]), 1.5)

    def test_no_seed_leakage(self):
        dev = {i: example(i % 2) for i in range(7)}
        altered = deepcopy(dev)
        altered[1]["high"]["met_boat_s"] = 0
        altered[1]["low"]["met_boat_s"] = 14400
        self.assertEqual(evaluate(dev)[1][1], evaluate(altered)[1][1])
        with self.assertRaises(ValueError):
            evaluate(dev, {1: example(1)})
        rows, rules = evaluate(dev, {1001: example(1), 1002: example(0)})
        self.assertEqual(rules[1001], rules[1002])
        self.assertEqual(
            [r["choice"] for r in rows if r["policy"] == "selector"], ["high", "low"]
        )
