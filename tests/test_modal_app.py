"""Offline tests for Modal runner helpers without requiring the modal package."""

import importlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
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

            def env(self, values):
                self.environment = values
                return self

            def add_local_dir(self, local, remote, **kwargs):
                self.source_dir = remote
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
        sys.modules.pop("rlmtc.cloud.modal_app", None)
        return importlib.import_module("rlmtc.cloud.modal_app")
    finally:
        if inserted_stub:
            sys.modules.pop("modal", None)


class ModalAppHelpers(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_modal_app()

    def test_images_can_import_mounted_sources_before_chdir(self):
        with patch.dict(sys.modules, {"modal": None}):
            module = _load_modal_app()
            for image in (module.CPU_IMAGE, module.GPU_IMAGE):
                paths = image.environment["PYTHONPATH"].split(":")
                self.assertIn(f"{image.source_dir}/src", paths)
                self.assertEqual(image.environment["RLMTC_ROOT"], image.source_dir)
            for name in (
                "configs/training.json",
                "configs/review.json",
                "configs/table_val.json",
                "scripts/train.sh",
                "src/rlmtc/config.py",
                "src/rlmtc/train/runner.py",
                "src/rlmtc/train/checkpoint.py",
                "src/rlmtc/cloud/modal_app.py",
            ):
                self.assertFalse(module.ignore_upload(Path(name)), name)

    def test_reader_cannot_be_trained(self):
        with self.assertRaisesRegex(ValueError, "inference-only"):
            self.mod.build_train_cmd("full", "8b")

    def test_aliases_and_ignores(self):
        self.assertEqual(self.mod.resolve_model_dir("4b"), "models/Qwen3-VL-4B-Instruct")
        self.assertEqual(self.mod.resolve_model_dir("8B"), "models/Qwen3-VL-8B-Instruct")
        self.assertEqual(self.mod.resolve_model_dir("custom/path"), "custom/path")
        for name in (
            "data",
            "models",
            "outputs",
            "tests",
            ".git",
            ".venv",
            ".env",
            ".aws/credentials",
            "swanlog/run-test/logs/debug.log",
            ".swanlab/.netrc",
            "src/rlmtc/train/.env",
            "src/rlmtc/__pycache__/a.pyc",
            "src/rlmtc/train/secret.py",
        ):
            self.assertTrue(self.mod.ignore_upload(Path(name)), name)
        for name in (
            "src",
            "src/rlmtc",
            "src/rlmtc/train",
            "src/rlmtc/eval",
            "src/rlmtc/cloud",
            "configs",
            "scripts",
            "pyproject.toml",
            "uv.lock",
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

    def test_commit_on_save_and_exit(self):
        committed = Event()
        with (
            TemporaryDirectory() as tmp,
            patch.object(self.mod, "VOLUME") as volume,
            patch.object(self.mod.subprocess, "run") as process,
        ):
            signal = Path(tmp) / "commit"
            volume.commit.side_effect = committed.set

            def train(cmd, env, check):
                signal.touch()
                self.assertTrue(committed.wait(8))
                self.assertFalse(signal.exists())

            process.side_effect = train
            self.mod._run_checked(["train"], {"RLMTC_COMMIT_FILE": str(signal)})
            self.assertEqual(volume.commit.call_count, 2)

    def test_single_gpu_submission(self):
        with patch.object(self.mod, "_with_runtime") as runtime:
            for bad in ({"gpu": "A100:2"}, {"memory": 80}, {"micro_batch": 3}, {"model": "8b"}):
                with self.assertRaises(ValueError):
                    self.mod.main(task="train", **bad)
            runtime.assert_not_called()
            self.mod.main(
                task="train",
                stage="full",
                memory=40,
                swanlab_secret="swanlab-secret",
                resume_from="/vol/outputs/run/sft/checkpoint-32",
            )
            args = runtime.return_value.spawn.call_args.kwargs
            self.assertEqual(args["swanlab_mode"], "online")
            self.assertEqual(args["memory"], 40)
            self.assertEqual(args["resume_from"], "/vol/outputs/run/sft/checkpoint-32")
            self.assertEqual(args["stage"], "full")
            self.assertRegex(args["job_id"], r"^[0-9a-f]{32}$")
            self.mod.main(
                task="train", stage="full", isolate_sft=True, resample=True, micro_batch=2
            )
            other = runtime.return_value.spawn.call_args.kwargs
            self.assertEqual(other["micro_batch"], 2)
            self.assertTrue(other["isolate_sft"] and other["resample"])
            self.assertNotEqual(args["job_id"], other["job_id"])

    def test_training_is_durable_and_reports_failures(self):
        with patch.object(self.mod, "_with_runtime") as runtime, patch("builtins.print") as output:
            fn = runtime.return_value
            call = fn.spawn.return_value
            call.object_id = "fc-example"
            call.get.side_effect = RuntimeError("trainer failed")
            with self.assertRaisesRegex(RuntimeError, "trainer failed"):
                self.mod.main(task="train", stage="pilot")
            fn.remote.assert_not_called()
            fn.spawn.assert_called_once()
            output.assert_called_once_with("[SUBMITTED] pilot | call=fc-example", flush=True)
            call.get.assert_called_once_with()
            call.cancel.assert_not_called()

    def test_detached_evaluation_reports_errors(self):
        for task in ("validate", "eval", "collab"):
            with self.subTest(task=task), patch.object(self.mod, "_with_runtime") as runtime:
                fn = runtime.return_value
                call = fn.spawn.return_value
                call.get.side_effect = RuntimeError("evaluation failed")
                with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
                    self.mod.main(task=task, run_dir="outputs/run/grpo")
                fn.spawn.assert_called_once()
                fn.remote.assert_not_called()
                call.get.assert_called_once_with()
                call.cancel.assert_not_called()

    def test_engine_routing(self):
        with patch.object(self.mod, "_with_runtime") as runtime:
            with self.assertRaisesRegex(ValueError, "Unknown GRPO engine"):
                self.mod.main(task="train", engine="invalid")
            runtime.assert_not_called()
            for engine in ("vllm", "transformers"):
                self.mod.main(task="train", stage="pilot", engine=engine)
                self.assertEqual(runtime.return_value.spawn.call_args.kwargs["engine"], engine)
                cmd = self.mod.build_train_cmd("pilot", "4b", engine=engine)
                self.assertEqual(cmd[-2:], ["--engine", engine])

    def test_grpo_experiments(self):
        with patch.object(self.mod, "_with_runtime") as runtime:
            for bad in ({"grpo_micro_batch": 16}, {"grpo_rank": 12}, {"pilot_steps": 100}):
                with self.assertRaises(ValueError):
                    self.mod.main(task="train", stage="smoke", **bad)
            runtime.assert_not_called()
            self.mod.main(
                task="train", stage="pilot", grpo_micro_batch=8, grpo_rank=64, pilot_steps=100
            )
            self.assertEqual(
                runtime.return_value.spawn.call_args.kwargs["overrides"],
                {"grpo_micro_batch": 8, "grpo_rank": 64, "pilot_steps": 100},
            )
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                self.mod.main(task="train", stage="pilot", from_base=True, isolate_sft=True)
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                self.mod.main(
                    task="train", stage="pilot", from_base=True, init_from_sft="/vol/sft/ckpt"
                )
            self.mod.main(
                task="train",
                stage="pilot",
                from_base=True,
                resample=True,
                pilot_steps=30,
                grpo_lr="1e-5",
                grpo_beta="0.001",
            )
            kwargs = runtime.return_value.spawn.call_args.kwargs
            self.assertTrue(kwargs["from_base"] and kwargs["resample"])
            self.assertEqual(
                kwargs["overrides"],
                {"pilot_steps": 30, "grpo_lr": "1e-5", "grpo_beta": "0.001"},
            )
            self.mod.main(task="cot-sft", model="4b")
            self.assertEqual(runtime.return_value.spawn.call_args.kwargs["model"], "4b")
            self.assertEqual(runtime.return_value.spawn.call_args.kwargs["batch_size"], 128)

    def test_eval_routing(self):
        with patch.object(self.mod, "_with_runtime") as runtime:
            for task in ("eval", "collab"):
                self.mod.main(task=task, model="8b", direct=True, resume=True)
                args = runtime.return_value.spawn.call_args.kwargs
                cmd = self.mod.build_eval_cmd(**args)
                self.assertIn("--resume", cmd)
                self.assertEqual(args["limit"], 0)
                if task == "collab":
                    self.assertIn("--reader", cmd)
                    self.assertIn("models/Qwen3-VL-4B-Instruct", cmd)
                    self.assertIn("--edit-mode", cmd)
                    self.assertEqual(args["max_new_tokens"], 1024)
                    self.assertEqual(args["batch_size"], 12)
                    self.assertEqual(args["edit_mode"], "overlay")
                    self.assertNotIn("--direct", cmd)
                    self.assertIn("outputs/collab/chart_val", cmd)
                else:
                    self.assertIn("--direct", cmd)
                    self.assertIn("models/Qwen3-VL-8B-Instruct", cmd)
                    self.assertEqual(args["max_new_tokens"], 512)
                    self.assertEqual(args["batch_size"], 4)
                    self.assertNotIn("--edit-mode", cmd)
                    self.assertNotIn("--reader", cmd)
                    self.assertIn("outputs/eval/chart_val.jsonl", cmd)
            with self.assertRaisesRegex(ValueError, "batch boundary"):
                self.mod.main(task="validate", run_dir="outputs/run/grpo", prefix=35)
            # Default validate limit is 128; explicit limit=0 evaluates the full split.
            self.mod.main(task="validate", run_dir="outputs/run/grpo", prefix=36, max_new_tokens=96)
            args = runtime.return_value.spawn.call_args.kwargs
            self.assertEqual(args["validation_run"], "outputs/run/grpo")
            self.assertEqual(args["limit"], 128)
            self.assertEqual(args["prefix"], 36)
            self.assertEqual(args["max_new_tokens"], 96)
            self.assertEqual(args["batch_size"], 4)
            self.mod.main(task="validate", run_dir="outputs/run/grpo", limit=0)
            self.assertEqual(runtime.return_value.spawn.call_args.kwargs["limit"], 0)
            self.mod.main(
                task="collab", model="4b", reader="8b", text_ablation=True, edit_mode="zoom"
            )
            args = runtime.return_value.spawn.call_args.kwargs
            self.assertTrue(args["text_ablation"])
            self.assertEqual(args["edit_mode"], "zoom")
            with self.assertRaisesRegex(ValueError, "edit-mode"):
                self.mod.main(task="collab", model="4b", reader="8b", edit_mode="invalid")

    def test_command_builders(self):
        train_cmd = self.mod.build_train_cmd("full", "4b", memory=40)
        self.assertEqual(
            train_cmd,
            [
                "bash",
                "scripts/train.sh",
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
            image_tokens=768,
            max_new_tokens=512,
            resume=True,
            out="outputs/eval/out.jsonl",
        )
        self.assertEqual(eval_cmd[:3], ["python", "-m", "rlmtc.eval.single"])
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
            image_tokens=768,
            max_new_tokens=1024,
            resume=True,
            text_ablation=True,
            edit_mode="zoom",
        )
        self.assertEqual(collab_cmd[:3], ["python", "-m", "rlmtc.eval.collab"])
        self.assertIn("models/Qwen3-VL-4B-Instruct", collab_cmd)
        self.assertIn("models/Qwen3-VL-8B-Instruct", collab_cmd)
        self.assertIn("--batch-size", collab_cmd)
        self.assertIn("--edit-mode", collab_cmd)
        self.assertIn("zoom", collab_cmd)
        self.assertIn("--text-ablation", collab_cmd)
        self.assertIn("--resume", collab_cmd)
        single_cmd = self.mod.build_eval_cmd(
            out="outputs/eval/single.jsonl",
            model="4b",
            text_ablation=True,
            edit_mode="zoom",
        )
        self.assertNotIn("--text-ablation", single_cmd)
        self.assertNotIn("--edit-mode", single_cmd)
