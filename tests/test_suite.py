"""统一入口的完整配对、预算隔离、模型复用和断点续跑。所有接口均为本地桩。"""

import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import run_s0_all
from relay.learning import Selector, summary
from relay.online import ONLINE
from relay.report import read
from relay.scenarios import Trace, config
from relay.suite import CONTROLLERS, quota
from relay.world import World


class SuiteTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def invoke(self, *params):
        with (
            patch.object(sys, "argv", ["run_s0_all.py", *map(str, params)]),
            redirect_stdout(StringIO()) as stream,
            redirect_stderr(stream),
        ):
            run_s0_all.main()
        return stream.getvalue()

    def tiny(self, root):
        c = config()
        c["slots"] = 6
        c["planner"].update(delay=0, period=1, http_retries=3)
        path = root / "tiny.json"
        path.write_text(json.dumps(c), encoding="utf8")
        return [
            "--scenario",
            "S11",
            "--seed",
            300,
            "--randomize",
            "--config",
            path,
            "--models",
            root / "models",
            "--out",
            root / "out",
            "--train-episodes",
            1,
            "--selector-episodes",
            1,
        ]

    def test_qos_high_level_preserves_mrlmn_observation_and_old_selector(self):
        old = config()
        new = dict(old, qos_planning=True)
        tr = Trace(old, "S11", 300, True)
        w, u = [World(c, tr, online_kind="mrlmn") for c in (old, new)]
        self.assertFalse(Selector(old, "mrlmn").qos)
        self.assertTrue(Selector(new, "mrlmn").qos)
        self.assertEqual((len(summary(w)), len(summary(u))), (14, 17))
        self.assertTrue((w.observation(True) == u.observation(True)).all())
        self.assertFalse(World(new, tr).qos_planning)

    def test_quota_dry_run_and_fail_fast(self):
        self.assertEqual(quota(8, 500, 1, 8, True), 8)
        self.assertEqual(quota(8, 129, 2, 8, True), 2)
        self.assertEqual(quota(8, 0, 1, 8, False), 8)
        with TemporaryDirectory() as d, patch("relay.provider.request.build_opener") as opener:
            params = ["--low-kind", "all", "--provider", "tongji", "--out", Path(d) / "out"]
            with self.assertRaises(SystemExit):
                self.invoke(*params, "--max-calls", 31)
            log = self.invoke(*params, "--max-calls", 256, "--dry-run")
            self.assertIn("最多 256 次", log)
            opener.assert_not_called()
            self.assertFalse(list(Path(d).iterdir()))

    @patch.dict(os.environ, {"TONGJI_API_KEY": "fixture-only"})
    @patch("relay.provider.request.build_opener")
    def test_all_controllers_and_resume_no_repeat_charges(self, build):
        with TemporaryDirectory() as d:
            root = Path(d)
            out = root / "out"
            # 全部接口超时，每组仅分到一次尝试，即使配置了重试也不能超额。
            build.return_value.open.side_effect = TimeoutError()
            args = [
                *self.tiny(root),
                "--low-kind",
                "all",
                "--provider",
                "tongji",
                "--model",
                "test-model",
                "--max-calls",
                32,
            ]
            self.invoke(*args)
            rows = read(out / "summary.csv")
            self.assertEqual(len(rows), 48)
            self.assertEqual(len({r["trace"] for r in rows}), 1)
            self.assertEqual(len(read(out / "comparison.csv")), 48)
            self.assertEqual(sum(int(r["api_attempts"]) for r in rows), 32)
            self.assertEqual(build.return_value.open.call_count, 32)
            for label, (kind, executor) in CONTROLLERS.items():
                group = [r for r in rows if r["controller"] == label]
                self.assertEqual({r["method"] for r in group}, {kind, *ONLINE})
                self.assertEqual({r["cf_executor"] for r in group}, {executor or ""})
                self.assertEqual(len({r["low_sha"] for r in group}), 1)
                self.assertEqual({r["low_kind"] for r in group}, {kind})
                self.assertTrue(
                    all(r["api_attempts"] == ("0" if r["method"] == kind else "1") for r in group)
                )
            self.assertEqual(len({r["selector_sha"] for r in rows if r["method"] in ONLINE}), 8)
            self.assertEqual(len({r["low_sha"] for r in rows if r["low_kind"] == "cfppo"}), 1)
            self.assertFalse((root / "models" / "selector").exists())
            self.assertTrue((root / "models/selector-mrlmn-qos/selector.pt").is_file())
            self.assertNotIn("fixture-only", (out / "suite.json").read_text(encoding="utf8"))
            self.assertTrue(
                any(
                    r["delta"] == "online-mrlmn" and r["metric"] == "qos_met"
                    for r in read(out / "paired.csv")
                )
            )
            self.invoke(*args, "--resume")
            self.assertEqual(build.return_value.open.call_count, 32)
            self.assertEqual(read(out / "summary.csv"), rows)
            with self.assertRaises(SystemExit):
                self.invoke(*args, "--resume", "--seed", 307)
            self.assertEqual(build.return_value.open.call_count, 32)

    @patch("relay.provider.request.build_opener")
    def test_mrlmn_only_needs_no_other_low_files(self, build):
        with TemporaryDirectory() as d:
            root = Path(d)
            self.invoke(*self.tiny(root), "--low-kind", "mrlmn", "--qos-planning", "--repeats", 2)
            self.assertEqual(len(list((root / "models").glob("*/*.pt"))), 2)
            rows = read(root / "out/summary.csv")
            self.assertEqual(len(rows), 10)
            self.assertEqual({r["low_kind"] for r in rows}, {"mrlmn"})
            self.assertEqual(
                {r["selector_reward"] for r in rows if r["method"] in ONLINE}, {"qos_score"}
            )
            self.assertEqual({r["kd_schedule"] for r in rows}, {"constant"})
            self.assertEqual(
                {r["mix_schedule"] for r in rows if r["method"] in ONLINE}, {"constant"}
            )
            self.assertEqual(len(read(root / "out/comparison.csv")), 5)
            build.assert_not_called()
