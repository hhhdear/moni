import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch
from simulate import feasible, link, network, simulate, transition

C = json.loads(Path(__file__).with_name("scenario.json").read_text())


class RelayTest(unittest.TestCase):
    def test_fspl(self):
        snr, rate = link((0, 0, 100), (100, 0, 100), C, 100)
        power = (299792458 / (4 * math.pi * C["fc"] * 100)) ** 2
        self.assertAlmostEqual(snr, power / 10 ** ((-174 + 70 + 6 - 30) / 10), places=6)
        self.assertAlmostEqual(rate, 1e7 * math.log2(1 + snr))

    def test_chain(self):
        def radio(p, q, *args):
            return (10, 100) if abs(p[0] - q[0]) <= 1 else (1, 5)

        x = [(i, 0, 100) for i in range(1, 4)]
        with patch("simulate.link", radio):
            args = ([(4, 0, 3)], 0, C)
            self.assertEqual(network(x, [20000] * 3, *args), ([1, 2, 3], [100]))
            self.assertEqual(network(x, [20000, 10000, 20000], *args), ([1, 0, 0], [0]))

    def test_empty_battery(self):
        self.assertEqual(
            transition(C["uav"], C["uav"], [2] * 4, [0] * 4, C), ([0] * 4, [2] * 4)
        )

    def test_constraints(self):
        rows = list(simulate(C))
        for a, b in zip(rows, rows[1:]):
            self.assertEqual(a["end_j"], b["start_j"])
            for i, p in enumerate(b["uav"]):
                self.assertTrue(feasible(p, i, b["uav"], C))
                self.assertLessEqual(math.dist(p, a["uav"][i]), C["step"])

    def test_score(self):
        row = next(simulate(C, False))
        self.assertEqual(row["mean_cost_j"], 752.5)
        self.assertAlmostEqual(
            row["objective"], 1 + 1e-8 * row["mean_bps"] + 0.25 - 10 * 752.5 / 100000
        )
