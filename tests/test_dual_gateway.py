"""Offline unit checks. No checkpoint, API, or archived results required."""

import unittest
from unittest.mock import patch

import numpy as np

from relay.dual_gateway import chains, placements, propose
from relay.lookahead import Planner
from relay.radio import snr
from relay.scenarios import Trace, config
from relay.world import World
from s11_physics import screen


class PhysicsTest(unittest.TestCase):
    def setUp(self):
        c = config()
        self.w = World(c, Trace(c, "S11", 300, True), online_kind="cfppo", balance=True)

    def test_coordinates_and_chain_cost(self):
        w = self.w
        coords, moves = placements(w, 0, 2)
        self.assertTrue(
            (coords >= w.c["lower"]).all() and (coords <= w.c["upper"]).all()
        )
        np.testing.assert_allclose(coords[moves == 0], w.x[0:1])
        paths = chains(w, 2, 2)
        self.assertTrue(paths)
        for ids, (cost, pos) in paths.items():
            self.assertEqual(len(set(ids)), len(ids))
            delta = pos - w.x[list(ids)]
            dist = (
                np.linalg.norm(delta[:, :, :2], axis=2) / w.moves[1, 0]
                + abs(delta[:, :, 2]) / w.moves[9, 2]
            )
            np.testing.assert_allclose(cost, dist.sum(1))
            ship = np.broadcast_to(w.c["ships"][0], pos[:, :1].shape)
            parents = np.concatenate([ship, pos[:, :-1]], axis=1)
            links = snr(pos, parents, w.wave, w.c)
            self.assertTrue((links >= 10 ** (w.c["threshold_db"] / 10)).all())

    def test_budget_no_lookahead(self):
        w = self.w
        x = w.x.copy()
        before = propose(w, span=2, keep=2, budget=8)
        plans, counts = before
        self.assertLessEqual(counts["evaluated"], 8)
        self.assertTrue(0 < len(plans) <= w.c["planner"]["candidates"])
        for plan in plans:
            a, b = plan["proposal_chains"]
            self.assertTrue(set(a).isdisjoint(b))
        w.trace.boats[1:] *= 0.5
        w.trace.outage[1:] = True
        w.trace.wave[1:] = 5
        self.assertEqual(propose(w, span=2, keep=2, budget=8), before)
        np.testing.assert_equal(w.x, x)
        w.outage = True
        self.assertFalse(propose(w)[0])
        with self.assertRaises(ValueError):
            propose(w, budget=0)

    def test_screen_rejects_lost_service_and_ties(self):
        w = self.w
        w.trace.wave[1:] = 7
        w.trace.outage[1:] = True

        def run(snapshot, plans=(), delay=0):
            world, _ = snapshot
            self.assertTrue((world.trace.wave == w.wave).all())
            self.assertFalse(world.trace.outage.any())
            name = plans[0]["name"] if plans else "local"
            gain, lost = {
                "local": (0, 0),
                "loss": (500, 5),
                "tie": (0, 0),
                "safe": (300, 0),
            }[name]
            return {"met_boat_s": gain, "lost_boat_s": lost, "energy_kj": 5}, []

        plans = [{"name": name} for name in ("loss", "tie", "safe")]
        snap = (w, Planner.for_executor(None, "A6-H1"))
        with patch("s11_physics.evaluate", side_effect=run):
            self.assertEqual(screen(snap, plans, 2)[0], plans[-1:])
            self.assertFalse(screen(snap, plans[:2], 2)[0])
        self.assertTrue(w.trace.outage[1:].all())


if __name__ == "__main__":
    unittest.main()
