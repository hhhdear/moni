"""在线分组必须使用同一底座，外部接口只用内存中的协议样例。"""

import csv
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Categorical

import run_s0_all
from relay.__main__ import make_policy, sha, write_csv
from relay.cfppo import guided_distribution
from relay.experiment import episode, metrics
from relay.learning import Selector
from relay.online import ONLINE
from relay.plans import check_path, current, verify
from relay.provider import Provider, payload
from relay.qos import QOS_POLICIES
from relay.report import summary
from relay.scenarios import Trace, config
from relay.world import World


class QoSOnlineTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.c = config()
        self.c["slots"] = 12
        self.c["planner"].update(delay=1, budget=1, mix=1, mix_schedule="constant")
        self.tr = Trace(self.c, "S11", 300, randomize=True)

    def test_joint_guidance_preserves_unassigned_and_normalizes(self):
        p = Categorical(probs=torch.tensor([0.2, 0.5, 0.3]))
        a = np.array([[0, 0], [1, 0], [0, 1]])
        g = np.array([[0.25, 0.75], [0.0, 0.0]])
        self.assertIs(guided_distribution(p, a, g, 0), p)
        self.assertIs(guided_distribution(p, a, np.zeros_like(g), 1), p)
        q = guided_distribution(p, a, g, 1.0)
        torch.testing.assert_close(q.probs, torch.tensor([0.175, 0.525, 0.3]))
        g[1] = [0.5, 0.5]
        torch.testing.assert_close(
            guided_distribution(p, a, g, 1).probs, torch.tensor([0.2, 0.6, 0.2])
        )
        # 两架机都必须移动的硬指令与约束矛盾，回退自主策略。
        g[:] = [0.0, 1.0]
        self.assertIs(guided_distribution(p, a, g, 0.3), p)

    def test_single_move_budget_and_qos_prompt(self):
        self.c["planner"]["horizon"] = 1
        for kind in QOS_POLICIES:
            w = World(self.c, self.tr, online_kind=kind)
            target = w.x.copy()
            target[:2] += w.moves[1]
            step = check_path(w, target, w.alive)
            self.assertEqual(step is None, kind == "cfppo")
            req = payload(w, [], False, "local-test")
            state = json.loads(req["messages"][1]["content"])
            self.assertEqual(
                state["max_moving_uavs_per_slot"], 1 if kind == "cfppo" else w.n
            )
            self.assertAlmostEqual(state["demand_per_usv_mbps"], w.demand / 1e6)
            self.assertEqual(len(state["shared_mbps"]), len(w.boats))
            plan = verify(w, {"xyz": w.x.tolist()})
            self.assertEqual(plan.features.shape, (8,))
            np.testing.assert_allclose(plan.features[-2:], [w.met, w.fill])
            self.assertEqual(current(w).name, kind.upper())

    @patch.dict(os.environ, {"TONGJI_API_KEY": "offline-test"})
    @patch("relay.provider.request.build_opener")
    def test_mock_teacher_reaches_all_qos_controllers_and_respects_constraints(self, build):
        # 只让第 7 架机向东。其余机恰处在目标位置。
        self.c["planner"]["delay"] = 0
        self.c["qos_planning"] = True
        for kind in (*QOS_POLICIES, "mrlmn", "energy"):
            w = World(self.c, self.tr)
            target = w.x.copy()
            target[6] += w.moves[1]
            msg = json.dumps({"plans": [{"name": "east", "xyz": target.tolist()}]})
            build.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"choices": [{"message": {"content": msg}}]}
            ).encode()
            for method in ONLINE:
                agent = make_policy(w, kind)
                with torch.no_grad():
                    for param in agent.actor.parameters():
                        param.zero_()
                agent.action_mode = "argmax"
                selector = Selector(self.c, kind)
                before = [p.clone() for p in agent.parameters()]
                api = Provider("tongji", "test-model", 1)
                # 强制选择第一个可行提案，用于隔离低层执行是否生效。
                with (
                    patch("torch.multinomial", return_value=torch.tensor([0])),
                    redirect_stdout(StringIO()),
                ):
                    rows, events = episode(
                        self.c, self.tr, method, agent, selector, api
                    )
                self.assertEqual(api.used, 1)
                body = json.loads(build.return_value.open.call_args.args[0].data)
                prompt = json.loads(body["messages"][1]["content"])
                self.assertEqual(prompt["policy"], kind)
                self.assertAlmostEqual(prompt["demand_per_usv_mbps"], w.demand / 1e6)
                self.assertEqual(len(prompt["shared_mbps"]), len(w.boats))
                self.assertEqual(rows[0]["actions"][6], 1)
                self.assertTrue(rows[0]["guide_changed_top"])
                if kind == "cfppo":
                    self.assertTrue(
                        all(np.count_nonzero(r["actions"]) <= 1 for r in rows)
                    )
                feedback = next(e for e in events if e["kind"] == "feedback")
                self.assertAlmostEqual(
                    feedback["discounted"], sum(r["qos_score"] for r in rows)
                )
                self.assertEqual(feedback["td"] is not None, method == "online")
                self.assertTrue(
                    all(
                        torch.equal(a, b)
                        for a, b in zip(before, agent.parameters(), strict=True)
                    )
                )
        self.assertEqual(build.return_value.open.call_count, 16)

    def test_outage_equals_autonomous_and_mismatch_rejected(self):
        self.tr.outage[:] = True
        w = World(self.c, self.tr)
        for kind in QOS_POLICIES:
            policy = make_policy(w, kind)
            policy.action_mode = "argmax"
            plain, _ = episode(self.c, self.tr, kind, policy)
            guided, events = episode(
                self.c,
                self.tr,
                "online",
                policy,
                Selector(self.c, kind),
                Provider("rule"),
            )
            self.assertFalse(events)
            np.testing.assert_array_equal(
                [r["actions"] for r in guided], [r["actions"] for r in plain]
            )
            self.assertEqual(metrics(guided, events, self.c)["guide_changed_slots"], 0)
            with self.assertRaisesRegex(ValueError, "底座"):
                episode(
                    self.c,
                    self.tr,
                    "online",
                    policy,
                    Selector(self.c),
                    Provider("rule"),
                )

    def test_matched_report(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = dict(
                low_kind="cfppo", action_mode="argmax", randomize=True, measured=False
            )
            (path / "settings.json").write_text(
                json.dumps(dict(args=args, config=self.c))
            )
            rows, ev = episode(self.c, self.tr, "hover")
            sample = dict(
                metrics(rows, ev, self.c),
                scenario="S11",
                seed=300,
                train_seed=11,
                trace="s",
                low_kind="cfppo",
                action_mode="argmax",
                low_sha="x",
                teacher="none",
                selector_sha="z",
                backend="rule",
                model="",
                selector_backend="rule",
            )
            write_csv(
                path / "summary.csv",
                [
                    dict(sample, method="cfppo"),
                    dict(sample, method="online", qos_met=sample["qos_met"] + 0.1),
                ],
            )
            out = path / "paired.csv"
            summary([path], out)
            with out.open() as f:
                entry = next(r for r in csv.DictReader(f) if r["metric"] == "qos_met")
            self.assertEqual(entry["delta"], "online-cfppo")
            self.assertAlmostEqual(float(entry["mean_difference"]), 0.1)

    @patch.dict(os.environ, {"TONGJI_API_KEY": "offline-test"})
    def test_first_paid_group_waits_for_second_checkpoint_validation(self):
        c = config()
        w = World(c, Trace(c, "S11", 300))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in QOS_POLICIES:
                file = root / f"{kind}.pt"
                low = make_policy(w, kind)
                torch.save(dict(kind=kind, state=low.state_dict(), origin={}), file)
                high = Selector(c, kind)
                origin = dict(
                    low_kind=kind, low_sha=sha(file) if kind == "qippo" else "mismatch"
                )
                out = root / f"selector-{kind}"
                out.mkdir()
                torch.save(
                    dict(kind="selector", state=high.state_dict(), origin=origin),
                    out / "selector.pt",
                )
            argv = [
                "run_s0_all.py",
                "--scenario",
                "S11",
                "--models",
                tmp,
                "--low-kind",
                "both",
                "--provider",
                "tongji",
                "--model",
                "offline",
                "--max-calls",
                "64",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run_s0_all, "run") as run,
                self.assertRaisesRegex(
                    ValueError, "cfppo 选择器训练时的低层检查点不一致"
                ),
            ):
                run_s0_all.main()
            run.assert_not_called()

    @patch.dict(os.environ, {"TONGJI_API_KEY": "offline-test"})
    def test_wrapper_separates_models_and_limits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in QOS_POLICIES:
                (root / f"{kind}.pt").touch()
            argv = [
                "run_s0_all.py",
                "--low-kind",
                "both",
                "--scenario",
                "S11",
                "--models",
                tmp,
                "--out",
                str(root.parent / (root.name + "-test")),
                "--provider",
                "tongji",
                "--model",
                "offline",
                "--max-calls",
                "65",
                "--train-selector",
                "--randomize",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run_s0_all, "run") as run,
                patch.object(run_s0_all, "print_summary"),
                redirect_stdout(StringIO()),
            ):
                run_s0_all.main()
            trains = [a.args for a in run.call_args_list if a.args[1] == "train"]
            tests = [a.args for a in run.call_args_list if a.args[1] == "run"]
            self.assertEqual(len(trains), 2)
            self.assertEqual(len(tests), 2)
            for kind, train, test in zip(QOS_POLICIES, trains, tests, strict=True):
                self.assertEqual(train[2], "selector")
                self.assertEqual(train[train.index("--provider") + 1], "rule")
                self.assertEqual(train[train.index("--low") + 1], root / f"{kind}.pt")
                self.assertEqual(
                    test[test.index("--selector") + 1],
                    root / f"selector-{kind}" / "selector.pt",
                )
                self.assertEqual(test[test.index("--max-calls") + 1], 32)
                self.assertEqual(test[test.index("--action-mode") + 1], "argmax")
                self.assertEqual(
                    test[test.index("--methods") + 1 : test.index("--seed")],
                    (kind, *ONLINE),
                )
