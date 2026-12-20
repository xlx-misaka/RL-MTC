"""Check the launcher matrix against the pinned Swift CLI without loading a model."""

import os
import subprocess
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from swift.arguments.rlhf_args import RLHFArguments
from swift.rlhf_trainers.args_mixin import RolloutTrainerArgumentsMixin
from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType

from train.launch import CONFIG, gpu_ids, plan, tier_for


@dataclass
class Batch(RolloutTrainerArgumentsMixin):
    world_size: int = 1
    num_generations: int = 4
    per_device_train_batch_size: int = 1


class Profiles(TestCase):
    def test_default_single_gpu(self):
        preview = subprocess.check_output(
            [sys.executable, "-m", "train.launch", "smoke", "--dry-run"],
            env={"CUDA_VISIBLE_DEVICES": "2,3", "PATH": os.environ["PATH"]},
            text=True,
        )
        self.assertIn("grpo-1x48-transformers", preview)
        self.assertIn(
            "CUDA_VISIBLE_DEVICES=2 NPROC_PER_NODE=1 IMAGE_MAX_TOKEN_NUM=896", preview
        )

    def test_matrix(self):
        parser = HfArgumentParser(DataClassType(RLHFArguments))
        for stage, strategy, tier, count in product(
            CONFIG["stages"], CONFIG["strategies"], CONFIG["hardware"], (1, 2, 4, 8)
        ):
            with self.subTest(stage=stage, strategy=strategy, tier=tier, count=count):
                args, meta = plan(stage, strategy, tier, count, "auto", {})
                self.assertEqual(args["model"].name, "Qwen3-VL-4B-Instruct")
                self.assertEqual(args["tuner_type"], "lora")
                cli = parser.parse_args(
                    [part for k, v in args.items() for part in ("--" + k, str(v))]
                )
                batch = Batch(
                    world_size=count,
                    per_device_train_batch_size=cli.per_device_train_batch_size,
                    generation_batch_size=cli.generation_batch_size,
                    num_generations=cli.num_generations,
                    steps_per_generation=None,
                )
                batch._init_generation_batch_params()
                assert batch.steps_per_generation is not None
                self.assertEqual(
                    cli.gradient_accumulation_steps
                    * count
                    * cli.per_device_train_batch_size,
                    8 * cli.num_generations,
                )
                self.assertEqual(
                    cli.gradient_accumulation_steps % batch.steps_per_generation, 0
                )
                self.assertEqual(cli.use_vllm, meta["engine"] == "vllm")
                self.assertEqual(cli.vllm_mode, "colocate" if cli.use_vllm else None)
                self.assertEqual(cli.callbacks, ["rlmtc_monitor"])
                self.assertEqual(
                    cli.loss_type, [CONFIG["strategies"][strategy]["loss_type"]]
                )

    def test_reader_is_inference_only(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text(
                '{"model_type":"qwen3_vl","text_config":{"hidden_size":4096}}'
            )
            for path in ("models/Qwen3-VL-8B-Instruct", directory):
                with self.assertRaisesRegex(ValueError, "inference-only"):
                    plan("smoke", "grpo", "40", 1, "auto", {"MODEL": path})

    def test_selection(self):
        self.assertEqual(gpu_ids("1,3"), ["1", "3"])
        self.assertEqual(
            [tier_for(x) for x in (39.5, 47, 79, 95)], ["40", "48", "80", "96"]
        )
        for value in ("0,0", "0,1,2", "", "-1"):
            with self.assertRaises(ValueError):
                gpu_ids(value)
        with self.assertRaises(ValueError):
            tier_for(24)
        for env in (
            {"GEN_BATCH": "3"},
            {"GEN_BATCH": "0"},
            {"IMAGE_MAX_TOKEN_NUM": "-5"},
            {"SEQS": "2"},
        ):
            with self.assertRaises(ValueError):
                plan("smoke", "grpo", "40", 2, "auto", env)
        args, _ = plan("full", "grpo", "96", 1, "auto", {})
        self.assertEqual(
            (
                args["generation_batch_size"],
                args["gradient_accumulation_steps"],
                args["max_steps"],
            ),
            (8, 32, 625),
        )
        args, _ = plan("smoke", "economy", "40", 2, "auto", {})
        self.assertEqual(
            (args["num_generations"], args["gradient_accumulation_steps"]), (2, 8)
        )
        self.assertNotIn("vllm_mode", args)
