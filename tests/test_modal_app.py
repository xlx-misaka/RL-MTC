"""Offline tests for modal_app helpers without requiring the modal package."""

import importlib
import sys
import types
from unittest import TestCase


def _load_modal_app():
    inserted_stub = False
    try:
        import modal  # noqa: F401
    except ImportError:
        stub = types.ModuleType("modal")
        stub._is_stub = True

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

    def test_aliases_and_ignores(self):
        self.assertEqual(
            self.mod.resolve_model_dir("4b"), "models/Qwen3-VL-4B-Instruct"
        )
        self.assertEqual(
            self.mod.resolve_model_dir("8B"), "models/Qwen3-VL-8B-Instruct"
        )
        self.assertEqual(self.mod.resolve_model_dir("custom/path"), "custom/path")
        for excluded in ("data", "models", "outputs", ".git", ".venv"):
            self.assertIn(excluded, self.mod.IGNORE_PATTERNS)

    def test_gpu_ids_for_count(self):
        self.assertEqual(self.mod.gpu_ids_for_count(1), "0")
        self.assertEqual(self.mod.gpu_ids_for_count(2), "0,1")
        self.assertEqual(self.mod.gpu_ids_for_count(4), "0,1,2,3")
        for bad in (0, 3, 5, -1):
            with self.assertRaises(ValueError):
                self.mod.gpu_ids_for_count(bad)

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
