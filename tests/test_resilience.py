"""抗干扰与被动接收验证。测试不使用已训练文件，不调用外部服务。"""

import unittest
from copy import deepcopy

import numpy as np

from relay.lookahead import frozen_world
from relay.passive import confidential_rates
from relay.qos import candidates, evaluate
from relay.radio import links, single_move_links, surface_inr
from relay.recovery import ReconnectA6, reconnect
from relay.resilience import reference, simulate, summary
from relay.scenarios import Trace, config
from relay.world import World


class TestResilience(unittest.TestCase):
    def setUp(self):
        self.c = config()
        self.ref = reference(self.c)
        self.trace = Trace(self.c, "S11", 0)
        self.w = World(self.c, self.trace, balance=True)

    def source(self, scale):
        return {"xyz": self.ref["xyz"], "power_w": scale * self.ref["critical_w"]}

    def test_reference_is_independent_of_test_trace(self):
        original = deepcopy(self.c)
        self.trace.boats[:] = 0
        self.assertEqual(reference(self.c), self.ref)
        self.assertEqual(original, self.c)
        self.assertEqual(self.ref["onset"], 31)
        self.assertEqual(self.ref["xyz"], [12000.0, -1000.0, 3])
        self.assertGreater(self.ref["critical_w"], 0)
        self.assertGreater(self.ref["critical_gain"], 0)

    def test_s11_zero_source_and_receiver_specific_noise(self):
        w = self.w
        args = (w.x, w.boats, w.wave)
        raw = links(*args, w.c)
        for e, f in zip(raw, links(*args, {**w.c, "cochannel": self.source(0)})):
            np.testing.assert_array_equal(e, f)
        src = self.source(1)
        ship, air, access = links(*args, {**w.c, "cochannel": src})
        iu, ish = surface_inr(src, w.x, w.wave, w.c)
        np.testing.assert_allclose(air * (1 + iu), raw[1])
        np.testing.assert_allclose(ship * (1 + ish), raw[0])
        self.assertTrue(np.all(access <= raw[2] + 1e-6))
        self.assertFalse(np.allclose(air, air.T))
        # 在冻结的参考路由上，首条被卡住的承载边恰好到达门限。
        self.assertAlmostEqual(
            10 * np.log10(air[7, 2]), self.c["threshold_db"], places=7
        )

    def test_directed_prediction_matches_full_rebuild(self):
        w = self.w
        w.c["cochannel"] = self.source(2.0)
        w.refresh()
        acts, (values, _loss, hops) = candidates(w, detail=True)
        for local, full in zip(
            single_move_links(w, acts), links(w.x + w.moves[acts], w.boats, w.wave, w.c)
        ):
            np.testing.assert_allclose(local, full)
        np.testing.assert_allclose(evaluate(w, acts), values)
        for i in [0, 1, len(acts) // 2, -1]:
            u = frozen_world(w)
            u.step(acts[i])
            np.testing.assert_array_equal(u.net.hops, hops[i])
            self.assertAlmostEqual(values[i, 4] * 2, u.met)

    def test_eve_only_affects_security(self):
        w = self.w
        row = w.step(np.zeros(w.n, int))
        orig = deepcopy(row)
        g = self.ref["critical_gain"]
        result = confidential_rates(
            row, self.c, self.ref["xyz"], [0.0, g * 0.99, g * 1.01, 1.0]
        )
        np.testing.assert_allclose(result[0], row["shared_bps"])
        self.assertTrue(np.all(np.diff(result, axis=0) <= 1e-7))
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result[1] >= w.demand))
        self.assertTrue(np.any(result[2] < w.demand))
        for k in row:
            np.testing.assert_equal(row[k], orig[k])
        with self.assertRaises(ValueError):
            confidential_rates(row, self.c, self.ref["xyz"], [-1.0])

    def test_lost_boats_stay_at_zero_and_recovery_is_legal(self):
        w = self.w
        self.assertFalse(reconnect(w))
        w.c["cochannel"] = self.source(2.0)
        w.refresh()
        self.assertEqual(w.net.coverage, 0)
        p = reconnect(w)
        self.assertTrue(p)
        before = w.x.copy()
        for i, a in enumerate(p):
            self.assertEqual(np.count_nonzero(a), 1)
            r = w.step(a)
            if i == 0:
                self.assertTrue(
                    np.all(
                        confidential_rates(r, self.c, self.ref["xyz"], [0.0, 1.0]) == 0
                    )
                )
        self.assertGreater(w.net.coverage, 0)
        self.assertFalse(np.allclose(w.x, before))

    def test_no_future_and_outage(self):
        w = self.w
        w.c["cochannel"] = self.source(2.0)
        w.refresh()
        original = reconnect(w)
        w.trace.wave[1:] = 0
        w.trace.boats[1:] = 0
        np.testing.assert_array_equal(original, reconnect(w))
        w.outage = True
        self.assertFalse(reconnect(w))
        z, _ = ReconnectA6(None).act(w)
        self.assertFalse(z.any())

    def test_paired_prefix_and_static_positions(self):
        c = {**self.c, "slots": 36}
        t = Trace(c, "S11", 300, True)
        clean = simulate(c, t, None, self.ref, 0, "A6")
        for method in ["freeze", "replay", "A6", "restore"]:
            rows = simulate(c, t, None, self.ref, 1, method, clean)
            for a, b in zip(clean[:30], rows[:30]):
                np.testing.assert_array_equal(a["actions"], b["actions"])
                self.assertEqual(a["qos_met"], b["qos_met"])
            np.testing.assert_allclose(rows[30]["uav"], clean[30]["uav"])
            if method == "freeze":
                for r in rows[30:]:
                    np.testing.assert_array_equal(r["uav"], clean[30]["uav"])
            if method == "replay":
                for a, b in zip(clean, rows):
                    np.testing.assert_array_equal(a["actions"], b["actions"])
            self.assertAlmostEqual(
                summary(c, self.ref, rows)["post_met"],
                np.mean([r["qos_met"] for r in rows[30:]]),
            )
        self.assertNotIn("cochannel", c)


if __name__ == "__main__":
    unittest.main()
