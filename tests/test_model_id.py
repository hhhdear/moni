"""模型参数误填不得触发实验、暴露输入或写入设置。只使用离线测试值。"""

import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

import run_s0_all
from relay import __main__ as cli
from relay.provider import ENDPOINT, Provider
from relay.scenarios import Trace, config
from relay.world import World


@patch.dict(os.environ, {"TONGJI_API_KEY": "fixture-only-credential"})
class ModelIdTests(unittest.TestCase):
    def test_reject_before_logging_writing_or_calling(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "unused"
            for value in ("sk-" + "example", "Bearer example", os.environ["TONGJI_API_KEY"]):
                for entry, args in [
                    (run_s0_all.main, ["--provider", "tongji", "--out", str(out)]),
                    (cli.main, ["run", "--out", str(out), "--seed", "300"]),
                    (
                        cli.main,
                        ["train", "selector", "--out", str(out), "--seed", "25", "--episodes", "4"],
                    ),
                    (cli.main, ["probe"]),
                ]:
                    log = StringIO()
                    with (
                        self.subTest(args=args),
                        patch.object(
                            sys, "argv", ["test", *args, "--model", value, "--max-calls", "1"]
                        ),
                        patch("run_s0_all.run") as launch,
                        patch("relay.provider.request.build_opener") as opener,
                        redirect_stdout(log),
                        redirect_stderr(log),
                        self.assertRaises(SystemExit) as caught,
                    ):
                        entry()
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn("TONGJI_API_KEY", log.getvalue())
                    self.assertNotIn(value, log.getvalue())
                    self.assertFalse(out.exists())
                    launch.assert_not_called()
                    opener.assert_not_called()

    def test_provider_checks_credentials_outside_cli(self):
        with self.assertRaisesRegex(ValueError, "模型 ID"):
            Provider("tongji", os.environ["TONGJI_API_KEY"], 1)
        self.assertEqual(
            Provider("tongji", "  DeepSeek-V4.1-Flash  ", 1).model, "DeepSeek-V4.1-Flash"
        )

    @patch("relay.provider.request.build_opener")
    def test_http_error_is_actionable_without_echoing_server_data(self, build):
        c = config()
        world = World(c, Trace(c, "S11", 300))
        api = Provider("tongji", "test-model", 1)
        build.return_value.open.side_effect = HTTPError(ENDPOINT, 400, "private reason", {}, None)
        log = StringIO()
        with redirect_stdout(log), self.assertRaisesRegex(RuntimeError, "HTTP 400.*--model") as err:
            api.query(world, [])
        self.assertNotIn("private reason", str(err.exception) + log.getvalue())
        self.assertEqual(api.used, 1)
