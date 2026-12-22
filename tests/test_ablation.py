"""预测一致性、历史回放、消融隔离和请求预算。测试不访问在线服务。"""

import csv
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from urllib.error import URLError

import numpy as np
import torch

from relay import ablation
from relay.__main__ import load_selector, make_policy
from relay.experiment import episode, metrics
from relay.handover import backup
from relay.learning import Selector
from relay.lookahead import Planner, frozen_world
from relay.provider import Provider, payload
from relay.qos import candidates, evaluate
from relay.radio import links, single_move_links
from relay.routing import balance_tree, diagnostics, path_load, pressure
from relay.scenarios import Trace, config
from relay.world import World


class AblationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.c = config()
        self.tr = Trace(self.c, "S11", 300, True)

    def test_subtree_flow_conservation_and_balance(self):
        # 两个直连出口 0/1，整个分支 3 -> 2 可从出口 0 转向出口 1。
        owner = np.array([[0, 0, 3, 3, -1]])
        parent = np.array([[4, 4, 0, 2]])
        hops = np.array([[1, 1, 2, 3]])
        cap = np.full((1, 4, 5), 2.0)
        air = np.ones((1, 4, 4))
        _, before = path_load(owner, parent)
        self.assertEqual(before.tolist(), [[4, 0, 2, 2]])
        chosen = balance_tree(owner, parent, hops, air, cap, 1.0, 1.0)
        self.assertEqual(chosen.tolist(), [[4, 4, 1, 2]])
        self.assertEqual(parent.tolist(), [[4, 4, 0, 2]])
        _, after = path_load(owner, chosen)
        self.assertEqual(after.tolist(), [[2, 2, 2, 2]])
        self.assertEqual(pressure(after, cap[:, :, 0], 1)[0][0], 0)
        for demand, threshold in [(0, 1), (1, 2)]:
            np.testing.assert_array_equal(
                balance_tree(owner, parent, hops, air, cap, demand, threshold), parent
            )

    def test_predictions_match_actual_expense_and_link_state(self):
        for enabled in (False, True):
            w = World(self.c, self.tr, balance=enabled)
            acts, (terms, loss, hops) = candidates(w, detail=True)
            x = w.x + w.moves[acts]
            for cached, full in zip(
                single_move_links(w, acts), links(x, w.boats, w.wave, w.c), strict=True
            ):
                np.testing.assert_allclose(cached, full, atol=1e-12)
            np.testing.assert_allclose(terms, evaluate(w, acts))
            for j in (0, 1, 15, len(acts) - 1):
                u = frozen_world(w)
                row = u.step(acts[j])
                np.testing.assert_array_equal(hops[j], u.net.hops)
                self.assertAlmostEqual(terms[j, 4] * 2, u.met)
                self.assertAlmostEqual(terms[j, 5] * 2, u.fill)
                self.assertAlmostEqual(
                    terms[j, 3], -self.c["weights"][2] * row["used_j"].mean() / self.c["capacity"]
                )
                if enabled:
                    self.assertAlmostEqual(loss[j], diagnostics(u.net, u.demand, u.c)["overload"])

    def test_no_future_trace_and_interrupt_in_flight(self):
        w = World(self.c, self.tr)
        plan = Planner(None, 3, 6, 0, 10)
        a, d = plan.act(w)
        self.assertEqual(d["planned_steps"], 3)
        self.tr.boats[1:] *= 0.5
        self.tr.failed[1:] = True
        self.tr.wave[1:] = 5
        self.tr.outage[1:] = True
        b, e = Planner(None, 3, 6, 0, 10).act(w)
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(d["predicted_return"], e["predicted_return"])
        self.assertFalse(w.history)
        self.assertEqual(w.slot, 1)
        w.step(a)
        a, _ = plan.act(w)
        self.assertFalse(plan.pending)
        self.assertFalse(a.any())

    def test_proactive_backup_creates_spare_gateway(self):
        w = World(self.c, self.tr, balance=True)
        w.slot = 90
        w.energy[0] = w.c["critical"] + 40 * w.cost[0, 0]
        w.refresh()
        self.assertEqual(sum(w.net.hops == 1), 1)
        moves, count = backup(w)
        self.assertTrue(0 < len(moves) < w.life[0])
        self.assertGreater(count, 0)
        u = frozen_world(w)
        for a in moves:
            self.assertEqual(np.count_nonzero(a), 1)
            u.step(a)
        self.assertGreaterEqual(sum(u.net.hops == 1), 2)
        self.assertGreaterEqual(u.net.removed[0], w.net.coverage)

    def test_prefix_only_requires_past_records(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "slots.csv"
            p.write_text("slot,actions\n1,[]\n2,[]\n")
            self.assertEqual(len(ablation.read_prefix(p, 3)), 2)
            with self.assertRaises(ValueError):
                ablation.read_prefix(p, 4)
            with self.assertRaises(ValueError):
                ablation.read_prefix(p, 1)

    def test_logged_recovery_without_future_information(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "results/s11-all-20261221_195830/cfppo/S11/300/online/slots.csv"
        )
        prefix = ablation.read_prefix(path, 187)
        w = World(self.c, self.tr)
        for r in prefix:
            w.step(ablation.prefix_action(w, r))
        self.assertEqual(w.met, 0)
        self.assertEqual(w.net.coverage, 1)
        self.assertEqual(diagnostics(w.net, w.demand, w.c)["used_gateways"], 1)
        # 不需要训练文件、在线接口或事后指定的移动序列。
        plan = Planner(None, 3, 6, 0, 10)
        for _ in range(3):
            a, _ = plan.act(w)
            self.assertLessEqual(np.count_nonzero(a), 1)
            w.step(a)
            self.assertEqual(w.net.coverage, 1)
        self.assertEqual(w.met, 1)
        self.assertEqual(diagnostics(w.net, w.demand, w.c)["used_gateways"], 2)
        with self.assertRaises(ValueError):
            ablation.prefix_action(w, prefix[0])

    def test_executor_consistency_and_isolated_selector(self):
        c = config()
        c["slots"] = 8
        tr = Trace(c, "S11", 300, True)
        policy = make_policy(World(c, tr), "cfppo")
        policy.action_mode = "argmax"
        for group, depth in [("A1", 1), ("A3", 1), ("A4", 3), ("A6", 3), ("A6", 1)]:
            if group != "A1":
                c["cf_executor"] = "A6-H1" if (group, depth) == ("A6", 1) else group
            rows, _ = episode(c, tr, "cfppo", policy)
            ref, _ = ablation.trial(c, tr, policy, group, depth, 6, 10, 0.5)
            np.testing.assert_array_equal([r["actions"] for r in rows], [r["actions"] for r in ref])
            np.testing.assert_allclose(
                [r["shared_bps"] for r in rows], [r["shared_bps"] for r in ref]
            )
            self.assertFalse(rows[-1]["actions"].any())
        with TemporaryDirectory() as d:
            path = Path(d) / "selector.pt"
            torch.save(
                dict(
                    kind="selector",
                    state=Selector(c, "cfppo").state_dict(),
                    origin=dict(low_sha="test", low_kind="cfppo"),
                ),
                path,
            )
            with self.assertRaisesRegex(ValueError, "执行方式"):
                load_selector(path, c, "cfppo", "test")

    def test_batch_command_runs_greedy_once_and_pairs_models(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            c = config()
            c["slots"] = 4
            (root / "config.json").write_text(json.dumps(c))
            model = make_policy(World(c, Trace(c, "S11", 11)), "cfppo")
            for seed in [11, 31]:
                folder = root / f"models{seed}"
                folder.mkdir()
                torch.save(
                    dict(
                        kind="cfppo", state=model.state_dict(), origin=dict(seed=seed, episodes=4)
                    ),
                    folder / "cfppo.pt",
                )
            out = root / "results"
            argv = [
                "ablation",
                "--models",
                str(root),
                "--train-seeds",
                "11",
                "31",
                "--config",
                str(root / "config.json"),
                "--out",
                str(out),
                "--groups",
                "A1",
                "A2",
                "A3",
                "A4",
                "A5",
                "A6",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("relay.provider.request.build_opener") as opener,
                redirect_stdout(StringIO()),
            ):
                ablation.main()
            opener.assert_not_called()
            with (out / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 11)
            self.assertEqual(len({r["trace"] for r in rows}), 1)
            self.assertEqual(sum(r["group"] == "A5" for r in rows), 1)
            self.assertTrue(all(r["requests"] == "0" for r in rows))
            for r in rows:
                expected = 0 if r["group"] in ("A1", "A2") else 0.5
                self.assertEqual(float(r["overload_weight"]), expected)
            with (out / "paired.csv").open() as f:
                pairs = list(csv.DictReader(f))
                self.assertTrue(all(r["pairs"] == "2" and r["traces"] == "1" for r in pairs))

    @patch.dict(os.environ, {"TONGJI_API_KEY": "fixture-only"})
    @patch("relay.provider.time.sleep")
    @patch("relay.provider.request.build_opener")
    def test_retries_redacted_and_charged_to_both_limits(self, opener, sleep):
        c = config()
        c["slots"] = 8
        c["planner"].update(budget=2, http_retries=5, max_tokens=256, delay=0, period=1)
        c["cf_executor"] = "A3"
        tr = Trace(c, "S11", 300, True)
        agent = make_policy(World(c, tr), "cfppo")
        agent.action_mode = "argmax"
        api = Provider("tongji", "test", 5)
        ok = MagicMock()
        ok.__enter__.return_value.read.return_value = (
            b'{"choices":[{"message":{"content":"{\\"plans\\":[]}"}}]}'
        )
        opened = opener.return_value.open
        opened.side_effect = [URLError(TimeoutError("private detail")), ok]
        rows, ev = episode(c, tr, "periodic", agent, Selector(c, "cfppo"), api)
        m = metrics(rows, ev, c)
        self.assertEqual((m["requests"], m["api_attempts"], m["requests_ok"]), (1, 2, 1))
        self.assertEqual((m["transport_timeouts"], api.used, opened.call_count), (1, 2, 2))
        self.assertNotIn("private detail", json.dumps(ev))
        self.assertEqual(json.loads(opened.call_args.args[0].data)["max_tokens"], 256)
        state = json.loads(
            payload(World(c, tr, balance=True), [], False, "test")["messages"][1]["content"]
        )
        self.assertIn("edge_load", state)
        api = Provider("tongji", "test", 1)
        opened.side_effect = TimeoutError()
        _, meta = api.query(World(c, tr), [])
        self.assertEqual(meta["attempts"], 1)
        self.assertEqual(meta["status"], "TimeoutError")
        self.assertEqual(sleep.call_count, 1)
