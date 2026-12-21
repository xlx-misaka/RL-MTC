"""Single-card pipeline tests using Swift CLI parsers and simulated checkpoints."""

import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from swift.arguments.rlhf_args import RLHFArguments
from swift.arguments.sft_args import SftArguments
from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType

from train import PLANNER
from train.launch import CONFIG, command, gpu_id, pipeline, plan, tier_for


class Profiles(TestCase):
    def test_default_single_gpu(self):
        preview = subprocess.check_output(
            [sys.executable, "-m", "train.launch", "smoke", "--dry-run"],
            env={"CUDA_VISIBLE_DEVICES": "2,3", "PATH": os.environ["PATH"]},
            text=True,
        )
        self.assertIn("sft-grpo-1x48", preview)
        self.assertIn("CUDA_VISIBLE_DEVICES=2 IMAGE_MAX_TOKEN_NUM=896", preview)
        self.assertLess(preview.index("swift sft"), preview.index("swift rlhf"))
        self.assertIn("--adapters", preview)

    def test_matrix(self):
        for phase, kind in (("sft", SftArguments), ("grpo", RLHFArguments)):
            parser = HfArgumentParser(DataClassType(kind))
            for stage, tier in product(CONFIG["stages"], CONFIG["hardware"]):
                args, meta = plan(
                    stage,
                    tier,
                    PLANNER,
                    Path("outputs"),
                    phase,
                    32 if stage == "smoke" else 1000,
                )
                if phase == "grpo":
                    args["adapters"] = "sft/checkpoint-63"
                cli = parser.parse_args(command(phase, args)[2:])
                self.assertEqual(cli.lora_rank, 32)
                self.assertEqual(cli.callbacks, ["rlmtc_monitor"])
                self.assertFalse(cli.add_version)
                self.assertEqual(
                    cli.gradient_accumulation_steps, 16 if phase == "sft" else 32
                )
                if phase == "grpo":
                    self.assertEqual(cli.num_generations, 4)
                    self.assertFalse(cli.use_vllm)
                    self.assertEqual(cli.max_steps, CONFIG["stages"][stage][1])
                else:
                    self.assertEqual(meta["steps"], 2 if stage == "smoke" else 63)

    def test_selection(self):
        self.assertEqual([tier_for(x) for x in (39.5, 47)], ["40", "48"])
        for value in ("0", "2", "GPU-abc", "MIG-abc"):
            self.assertEqual(gpu_id(value), value)
        for value in ("0,1", "", "-1", "01", "GPU-abc,0"):
            self.assertRaises(ValueError, gpu_id, value)
        self.assertRaises(ValueError, tier_for, 24)
        with self.assertRaisesRegex(ValueError, "inference-only"):
            plan("full", "48", "models/Qwen3-VL-8B-Instruct", Path("out"), "sft")

    def test_handoff(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text(
                '{"model_type":"qwen3_vl","text_config":{"hidden_size":2560,"num_hidden_layers":36}}'
            )
            (model / "model.safetensors").touch()
            for name in ("pilot_5000", "smoke_32"):
                (root / f"{name}.jsonl").touch()

            def demos(data, dest, smoke):
                dest.mkdir(parents=True)
                (dest / "manifest.jsonl").touch()
                return 32

            calls = []

            def run(phase, args, meta, preview):
                calls.append((phase, args))
                folder = args["output_dir"]
                path = folder / f"checkpoint-{meta['steps']}"
                path.mkdir(parents=True)
                (folder / "profile.json").write_text(json.dumps(meta))
                (path / "adapter_model.safetensors").write_bytes(b"lora")
                (path / "adapter_config.json").write_text('{"r":32,"lora_alpha":64}')
                (path / "trainer_state.json").write_text(
                    json.dumps(
                        {"global_step": meta["steps"], "max_steps": meta["steps"]}
                    )
                )

            with (
                patch("train.demos.build", demos),
                patch("train.vtool.convert"),
                patch("train.launch.launch", run),
            ):
                pipeline("smoke", "48", model, root / "first", root)
                parent = root / "first/sft/checkpoint-2"
                self.assertEqual([phase for phase, _ in calls], ["sft", "grpo"])
                self.assertEqual(calls[-1][1]["adapters"], parent)
                self.assertNotIn("resume_from_checkpoint", calls[-1][1])
                calls.clear()
                pipeline("smoke", "48", model, root / "handoff", root, parent)
                self.assertEqual([phase for phase, _ in calls], ["grpo"])
                self.assertEqual(calls[0][1]["adapters"], parent)
                finished = root / "first/grpo/checkpoint-4"
                with self.assertRaisesRegex(ValueError, "already completed"):
                    pipeline("smoke", "48", model, root / "finished", root, finished)
                ckpt = root / "first/grpo/checkpoint-2"
                ckpt.mkdir()
                (ckpt / "trainer_state.json").write_text(
                    '{"global_step":2,"max_steps":4}'
                )
                mid = root / "first/sft/checkpoint-1"
                mid.mkdir()
                (mid / "trainer_state.json").write_text(
                    '{"global_step":1,"max_steps":2}'
                )
                calls.clear()
                pipeline("smoke", "48", model, root / "partial", root, mid)
                self.assertEqual([phase for phase, _ in calls], ["sft", "grpo"])
                self.assertEqual(calls[0][1]["resume_from_checkpoint"], mid)
                self.assertEqual(
                    calls[1][1]["adapters"], root / "partial/sft/checkpoint-2"
                )
                calls.clear()
                pipeline("smoke", "48", model, root / "second", root, ckpt)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1]["resume_from_checkpoint"], ckpt)
                self.assertNotIn("adapters", calls[0][1])
                (parent / "adapter_model.safetensors").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "sft_identity"):
                    pipeline("smoke", "48", model, root / "third", root, ckpt)
