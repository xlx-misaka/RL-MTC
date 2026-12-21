"""Offline tests for modal_app helpers without requiring the modal package."""

import importlib
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock, patch


def _load_modal_app():
    inserted_stub = False
    try:
        import modal  # noqa: F401
    except ImportError:
        stub = MagicMock()

        class _FakeImage:
            @classmethod
            def debian_slim(cls, **kwargs):
                return cls()

            def apt_install(self, *args, **kwargs):
                return self

            def uv_sync(self, *args, **kwargs):
                return self

            def pip_install(self, *args, **kwargs):
                return self

            def env(self, *args, **kwargs):
                return self

            def add_local_dir(self, *args, **kwargs):
                return self

        class _FakeVolume:
            @classmethod
            def from_name(cls, *args, **kwargs):
                return cls()

        class _FakeSecret:
            @classmethod
            def from_name(cls, name):
                return name

        class _FakeApp:
            def __init__(self, name):
                self.name = name

            def function(self, **kwargs):
                return lambda fn: fn

            def local_entrypoint(self, **kwargs):
                return lambda fn: fn

        stub.App = _FakeApp
        stub.Image = _FakeImage
        stub.Volume = _FakeVolume
        stub.Secret = _FakeSecret
        sys.modules["modal"] = stub
        inserted_stub = True
    try:
        sys.modules.pop("modal_app", None)
        return importlib.import_module("modal_app")
    finally:
        if inserted_stub:
            sys.modules.pop("modal", None)


class ModalAppHelpers(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_modal_app()

    def test_reader_cannot_be_trained(self):
        with self.assertRaisesRegex(ValueError, "inference-only"):
            self.mod.build_train_cmd("full", "8b")

    def test_aliases_and_ignores(self):
        self.assertEqual(
            self.mod.resolve_model_dir("4b"), "models/Qwen3-VL-4B-Instruct"
        )
        self.assertEqual(
            self.mod.resolve_model_dir("8B"), "models/Qwen3-VL-8B-Instruct"
        )
        self.assertEqual(self.mod.resolve_model_dir("custom/path"), "custom/path")
        for name in (
            "data",
            "models",
            "outputs",
            ".git",
            ".venv",
            ".env",
            ".aws/credentials",
            "swanlog/run-test/logs/debug.log",
            ".swanlab/.netrc",
            "train/.env",
            "tests/__pycache__/a.pyc",
            "train/secret.json",
            "train/secret.py",
            "train/../x.py",
        ):
            self.assertTrue(self.mod.ignore_upload(Path(name)), name)
        for name in (
            "train",
            "prep",
            "tests",
            "train/run.sh",
            "train/launch.py",
            "train/profiles.json",
            "train/warehouse_prompts.json",
            "tests/test_turn.py",
            "prep/build.py",
            "modal_app.py",
        ):
            self.assertFalse(self.mod.ignore_upload(Path(name)), name)

    def test_swanlab_modes(self):
        resolve = self.mod.resolve_swanlab_mode
        self.assertEqual(resolve("auto", "swanlab-secret"), "online")
        self.assertEqual(resolve("auto", ""), "offline")
        self.assertEqual(resolve("offline", "swanlab-secret"), "offline")
        self.assertEqual(resolve("disabled", ""), "disabled")
        for mode in ("online", "typo"):
            with self.assertRaises(ValueError):
                resolve(mode, "")

    def test_single_gpu_submission(self):
        with patch.object(self.mod, "_with_runtime") as runtime:
            for bad in ({"gpu": "A100:2"}, {"memory": 80}, {"model": "8b"}):
                with self.assertRaises(ValueError):
                    self.mod.main(task="train", **bad)
            runtime.assert_not_called()
            self.mod.main(
                task="train",
                stage="full",
                memory=40,
                swanlab_secret="swanlab-secret",
                resume="/vol/outputs/run/sft/checkpoint-32",
            )
            args = runtime.return_value.remote.call_args.kwargs
            self.assertEqual(args["swanlab_mode"], "online")
            self.assertEqual(args["memory"], 40)
            self.assertEqual(args["resume"], "/vol/outputs/run/sft/checkpoint-32")
            self.assertEqual(args["stage"], "full")

    def test_eval_routing(self):
        with patch.object(self.mod, "_with_runtime") as runtime:
            for task in ("eval", "collab"):
                self.mod.main(task=task, model="8b", direct=True, resume_eval=True)
                args = runtime.return_value.remote.call_args.kwargs
                cmd = self.mod.build_eval_cmd(**args)
                self.assertIn("--resume", cmd)
                if task == "collab":
                    self.assertIn("--reader", cmd)
                    self.assertIn(self.mod.PLANNER, cmd)
                    self.assertNotIn("--direct", cmd)
                    self.assertIn("outputs/collab/chart_val", cmd)
                else:
                    self.assertIn("--direct", cmd)
                    self.assertIn(self.mod.READER, cmd)
                    self.assertNotIn("--reader", cmd)
                    self.assertIn("outputs/eval/chart_val.jsonl", cmd)
            self.mod.main(task="validate", run_dir="outputs/run/grpo")
            args = runtime.return_value.remote.call_args.kwargs
            self.assertEqual(args["validation_run"], "outputs/run/grpo")
            self.assertEqual(args["limit"], 64)

    def test_command_builders(self):
        train_cmd = self.mod.build_train_cmd("full", "4b", memory=40)
        self.assertEqual(
            train_cmd,
            [
                "bash",
                "train/run.sh",
                "full",
                "--model",
                "models/Qwen3-VL-4B-Instruct",
                "--memory",
                "40",
            ],
        )
        eval_cmd = self.mod.build_eval_cmd(
            model="4b",
            adapter="/vol/outputs/ckpt",
            split="chart_val",
            limit=64,
            direct=False,
            batch_size=4,
            image_tokens=896,
            max_new_tokens=512,
            resume=True,
            out="outputs/eval/out.jsonl",
        )
        self.assertIn("--adapter", eval_cmd)
        self.assertIn("--image-tokens", eval_cmd)
        self.assertIn("--resume", eval_cmd)
        self.assertIn("--system", eval_cmd)
        self.assertNotIn("--direct", eval_cmd)

        collab_cmd = self.mod.build_eval_cmd(
            out="outputs/collab/chart_test",
            model="4b",
            reader="8b",
            adapter="/vol/outputs/ckpt",
            split="chart_test",
            batch_size=4,
            image_tokens=896,
            resume=True,
        )
        self.assertEqual(collab_cmd[0:2], ["python", "train/eval_collab.py"])
        self.assertIn("models/Qwen3-VL-4B-Instruct", collab_cmd)
        self.assertIn("models/Qwen3-VL-8B-Instruct", collab_cmd)
        self.assertIn("--batch-size", collab_cmd)
        self.assertIn("--resume", collab_cmd)
