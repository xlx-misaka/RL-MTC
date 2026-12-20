"""Offline tests for modal_app helpers without requiring the modal package."""

import importlib
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock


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
            "wandb/latest-run/debug.log",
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

    def test_gpu_ids_for_count(self):
        self.assertEqual(self.mod.gpu_ids_for_count(1), "0")
        self.assertEqual(self.mod.gpu_ids_for_count(2), "0,1")
        self.assertEqual(self.mod.gpu_ids_for_count(4), "0,1,2,3")
        for bad in (0, 3, 5, -1):
            with self.assertRaises(ValueError):
                self.mod.gpu_ids_for_count(bad)

    def test_wandb_modes(self):
        resolve = self.mod.resolve_wandb_mode
        self.assertEqual(resolve("auto", "wandb-secret"), "online")
        self.assertEqual(resolve("auto", ""), "offline")
        self.assertEqual(resolve("offline", "wandb-secret"), "offline")
        self.assertEqual(resolve("disabled", ""), "disabled")
        for mode in ("online", "typo"):
            with self.assertRaises(ValueError):
                resolve(mode, "")

    def test_dual_gpu_profile(self):
        cmd = self.mod.build_train_cmd(
            "pilot", "4b", strategy="economy", gpus="0,1", memory=40
        )
        self.assertEqual(cmd[cmd.index("--memory") + 1], "40")
        self.assertEqual(cmd[cmd.index("--gpus") + 1], "0,1")
        self.assertEqual(cmd[cmd.index("--strategy") + 1], "economy")

    def test_command_builders(self):
        train_cmd = self.mod.build_train_cmd(
            "full", "4b", strategy="grpo", engine="vllm", gpus="0"
        )
        self.assertEqual(
            train_cmd,
            [
                "bash",
                "train/run.sh",
                "full",
                "--model",
                "models/Qwen3-VL-4B-Instruct",
                "--gpus",
                "0",
                "--memory",
                "auto",
                "--strategy",
                "grpo",
                "--engine",
                "vllm",
            ],
        )

        eval_cmd = self.mod.build_eval_cmd(
            model="4b",
            adapter="/vol/outputs/ckpt",
            split="chart_val",
            limit=64,
            direct=False,
            batch_size=4,
            image_tokens=1152,
            max_new_tokens=512,
            resume=True,
            out="outputs/eval/out.jsonl",
        )
        self.assertIn("--adapter", eval_cmd)
        self.assertIn("--image-tokens", eval_cmd)
        self.assertIn("--resume", eval_cmd)
        self.assertIn("--system", eval_cmd)
        self.assertNotIn("--direct", eval_cmd)

        collab_cmd = self.mod.build_collab_cmd(
            out="outputs/collab/chart_test",
            planner="4b",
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
