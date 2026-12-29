import unittest

import numpy as np

import s11_expand as e


class Expand(unittest.TestCase):
    def test_motion(self):
        c = e.sim.config()
        w = e.Ocean(c, e.sim.Trace(c, "S11", 2301, True), balance=True)
        w.ref = e.reference(c)
        w.mode = "moving"
        w.slot = w.ref["onset"]
        w.refresh()
        initial = w.c["cochannel"]["xyz"].copy()
        self.assertEqual(initial, w.ref["xyz"])
        w.slot += 1
        w.refresh()
        self.assertEqual(w.c["cochannel"]["xyz"][1], initial[1] + 25)
        self.assertEqual(w.ref["xyz"], initial)
        self.assertEqual(c.get("cochannel"), None)

    def test_search(self):
        def f(m, l):
            return {"met_boat_s": m, "lost_boat_s": l, "energy_kj": 1, "mean_fill": 0.5}

        ms = [f(5, 4), f(20, 5), f(10, 4), f(5, 0)]
        self.assertEqual(e.rank(ms, False), 2)
        self.assertEqual(e.rank(ms, True), 3)

    def test_candidates(self):
        pool = [
            {
                "name": str(i),
                "proposal_chains": [[1], [2 if i < 4 else i]],
                "static_met_boats": 10,
                "estimated_moves": i,
            }
            for i in range(9)
        ]
        options = e.layout_options(pool)
        self.assertEqual(options[:3], pool[:3])
        self.assertEqual(len(options), 6)
        self.assertEqual(len(set(map(e.pair_id, options))), 3)

    def test_frozen_motion(self):
        c = e.sim.config()
        w = e.Ocean(c, e.sim.Trace(c, "S11", 2301, True), balance=True)
        w.ref = e.reference(c)
        w.slot = w.ref["onset"]
        w.mode = "moving"
        w.refresh()
        agent = e.sim.make_policy(w, "cfppo")
        p = e.sim.Planner.for_executor(agent, "A6-H1")
        a = e.rollout((w, p), [], None, True, True)
        w.mode = "static"
        b = e.rollout((w, p), [], None, True, True)
        self.assertEqual(a, b)
        self.assertEqual(w.slot, 31)
        self.assertTrue(np.allclose(w.c["cochannel"]["xyz"], w.ref["xyz"]))


class LocalPilot(unittest.TestCase):
    def test_no_hindsight(self):
        import s11_role_pilot as pilot

        for seed in pilot.SEEDS:
            a, b = (
                e.io.read(pilot.ARCHIVE / f"{seed}_{mode}.json")
                for mode in ("static", "moving")
            )
            pa = pilot.payload(a, "example")
            self.assertEqual(pa, pilot.payload(b, "example"))
            del a["actual"]
            del a["mode"]
            self.assertEqual(pa, pilot.payload(a, "example"))

    def test_resume_deadline(self):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch

        import s11_role_pilot as pilot

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                pilot.sim, "query", return_value=([6], {"status": "ok", "seconds": 11})
            ) as q,
        ):
            a = SimpleNamespace(
                model="example", live=True, max_calls=1, out=e.Path(tmp)
            )
            pilot.run(a)
            pilot.run(a)
            q.assert_called_once()
            import csv

            with (a.out / "paired.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(r["changed"] == "False" for r in rows))
