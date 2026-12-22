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

from rlmtc.config import ENGINES, PLANNER
from rlmtc.train import planner, runner
from rlmtc.train.checkpoint import RESUME_FILES, fingerprint, latest_saved, mark_saved


class Profiles(TestCase):
    def test_replayed_modal_input(self):
        job = "a" * 32
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "outputs/full"

            def save(phase, step, attempt="first", token=job):
                folder = base / f"run-{attempt}" / phase / f"checkpoint-{step}"
                folder.mkdir(parents=True)
                total = 625 if phase == "grpo" else 63
                profile = dict(phase=phase, stage="full", steps=total, memory_tier=40)
                (folder.parent / "profile.json").write_text(json.dumps(profile))
                run_meta = dict(job_id=token)
                (folder.parent.parent / "run.json").write_text(json.dumps(run_meta))
                for name in RESUME_FILES:
                    (folder / name).write_bytes(b"example")
                state = dict(global_step=step, max_steps=total)
                (folder / "trainer_state.json").write_text(json.dumps(state))
                mark_saved(folder)
                return folder

            save("grpo", 625, attempt="other", token="b" * 32)
            self.assertEqual(latest_saved(base, job), (None, None))
            parent = save("sft", 63)
            self.assertEqual(latest_saved(base, job)[0], parent)
            first = save("grpo", 50)
            partial = save("grpo", 100, attempt="partial")
            (partial / "optimizer.pt").write_bytes(b"short")
            self.assertEqual(latest_saved(base, job)[0], first)
            newer = save("grpo", 100, "retry")
            incomplete = save("grpo", 150, "incomplete")
            (incomplete / "complete.json").unlink()
            with (
                patch.object(runner, "REPO_ROOT", Path(tmp)),
                patch.object(runner, "detect_gpu", return_value=47),
                patch.object(runner, "run_pipeline") as mock_pipeline,
                patch.dict(os.environ, {"RLMTC_JOB_ID": job}),
                patch.object(sys, "argv", ["runner", "full"]),
            ):
                runner.main()
                self.assertEqual(mock_pipeline.call_args.args[1], "40")
                self.assertEqual(mock_pipeline.call_args.args[5], newer)
                self.assertNotEqual(mock_pipeline.call_args.args[3], newer.parent.parent)
                save("grpo", 625, "done")
                runner.main()
                mock_pipeline.assert_called_once()

    def test_manual_resume_inherits_memory_tier(self):
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "grpo/checkpoint-10"
            checkpoint.mkdir(parents=True)
            (checkpoint.parent / "profile.json").write_text('{"memory_tier":40}')
            with (
                patch.object(runner, "run_pipeline") as start,
                patch.object(
                    sys, "argv", ["runner", "pilot", "--dry-run", "--resume-from", str(checkpoint)]
                ),
            ):
                runner.main()
            self.assertEqual(start.call_args.args[1], "40")

    def test_dated_run_names_and_recovery(self):
        job = "c" * 32
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"SWANLAB_EXPERIMENT_NAME": ""}):
            base = Path(tmp) / "pilot"
            run = runner.create_run(base, "40", job, None)
            self.assertRegex(run.name, r"^[0-9]{8}-[0-9]{4}-pilot-[a-f0-9]{4}$")
            self.assertNotIn(job, run.name)
            info = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(info["job_id"], job)
            self.assertEqual(info["engine"], "vllm")
            self.assertTrue(info["started_at"].endswith("+08:00"))
            for phase in ("sft", "grpo"):
                self.assertEqual(info["experiment_names"][phase], f"{run.name}-{phase}")
            folder = run / "grpo/checkpoint-25"
            folder.mkdir(parents=True)
            for name in RESUME_FILES:
                (folder / name).write_bytes(b"data")
            (folder / "trainer_state.json").write_text('{"global_step":25,"max_steps":50}')
            (folder.parent / "profile.json").write_text(
                '{"stage":"pilot","phase":"grpo","steps":50,"memory_tier":40}'
            )
            mark_saved(folder)
            self.assertEqual(latest_saved(base, job)[0], folder)
            self.assertEqual(latest_saved(base, "d" * 32), (None, None))
            os.environ["SWANLAB_EXPERIMENT_NAME"] = "对照 / beta-01"
            retry = runner.create_run(base, "40", job, folder, resample=True)
            self.assertEqual(retry.parent, base)
            self.assertRegex(retry.name, r"^\d{8}-\d{4}-pilot-对照-beta-01-[a-f0-9]{4}$")
            info = json.loads((retry / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(info["resume_from"], str(folder))
            self.assertTrue(info["resample"])
            self.assertEqual(info["generation_batch_size"], 8)
            self.assertEqual(info["experiment_names"]["grpo"], f"{retry.name}-grpo")
            self.assertEqual(latest_saved(base, job)[0], folder)

    def test_default_single_gpu(self):
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        preview = subprocess.check_output(
            [sys.executable, "-m", "rlmtc.train.runner", "smoke", "--dry-run"],
            env={"CUDA_VISIBLE_DEVICES": "2,3", "PATH": os.environ["PATH"], "PYTHONPATH": repo_src},
            text=True,
        )
        self.assertIn("sft-grpo-1x48", preview)
        self.assertIn("CUDA_VISIBLE_DEVICES=2 IMAGE_MAX_TOKEN_NUM=896", preview)
        self.assertLess(preview.index("swift sft"), preview.index("[MERGE]"))
        self.assertLess(preview.index("[MERGE]"), preview.index("swift rlhf"))
        self.assertIn("sft/merged", preview)
        self.assertIn("rlmtc/train/plugin.py", preview)
        self.assertNotIn("--adapters", preview)

    def test_merged_model_resolution(self):
        from swift.model.model_meta import get_model_info_meta
        from swift.template.register import get_template_meta

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            merged = root / "sft/merged"
            merged.mkdir(parents=True)
            (merged / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_vl",
                        "architectures": ["Qwen3VLForConditionalGeneration"],
                    }
                )
            )
            args, _ = planner.build_plan("pilot", "40", PLANNER, root, "grpo")
            args["model"] = merged
            parser = HfArgumentParser(DataClassType(RLHFArguments))
            cli = parser.parse_args(planner.build_command("grpo", args)[2:])
            info, meta = get_model_info_meta(cli.model, model_type=cli.model_type)
            self.assertEqual(info.model_type, "qwen3_vl")
            self.assertEqual(meta.model_type, "qwen3_vl")
            self.assertEqual(info.task_type, "causal_lm")
            template = get_template_meta(info, meta, template_type=cli.template)
            self.assertEqual(template.template_type, "qwen3_vl")

    def test_matrix(self):
        cfg = planner.CONFIG
        for phase, kind in (("sft", SftArguments), ("grpo", RLHFArguments)):
            parser = HfArgumentParser(DataClassType(kind))
            for stage, tier in product(cfg["stages"], cfg["hardware"]):
                args, meta = planner.build_plan(
                    stage,
                    tier,
                    PLANNER,
                    Path("outputs"),
                    phase,
                    32 if stage == "smoke" else 2000,
                )
                if phase == "grpo":
                    args["model"] = Path("outputs/sft/merged")
                cli = parser.parse_args(planner.build_command(phase, args)[2:])
                self.assertEqual(cli.per_device_train_batch_size, 4)
                self.assertEqual(cli.lora_rank, 32)
                self.assertEqual(cli.callbacks, ["rlmtc_monitor"])
                self.assertFalse(cli.add_version)
                self.assertEqual(
                    cli.gradient_accumulation_steps,
                    4 if phase == "sft" else (8 if stage == "smoke" else 16),
                )
                if phase == "grpo":
                    dynamic = parser.parse_args(
                        planner.build_command(
                            phase, {**args, "dynamic_sample": "true", "max_resample_times": 1}
                        )[2:]
                    )
                    self.assertTrue(dynamic.dynamic_sample)
                    self.assertEqual(dynamic.max_resample_times, 1)
                    self.assertEqual(cli.num_generations, 8)
                    self.assertEqual(cli.generation_batch_size, 16)
                    self.assertAlmostEqual(cli.beta, 0.005)
                    self.assertAlmostEqual(cli.temperature, 1.1)
                    self.assertTrue(cli.use_vllm)
                    self.assertEqual(cli.vllm_mode, "colocate")
                    self.assertEqual(cli.sleep_level, 1)
                    self.assertEqual(cli.vllm_max_model_len, 4096)
                    self.assertEqual(cli.vllm_max_num_seqs, 4)
                    self.assertAlmostEqual(cli.vllm_gpu_memory_utilization, 0.38)
                    self.assertEqual(
                        json.loads(cli.vllm_limit_mm_per_prompt), {"image": 2, "video": 0}
                    )
                    self.assertEqual(cli.max_steps, cfg["stages"][stage][1])
                else:
                    self.assertAlmostEqual(cli.learning_rate, 1e-5)
                    self.assertEqual(meta["steps"], 2 if stage == "smoke" else 125)

    def test_engine_handoff_and_consistency(self):
        for engine in ENGINES:
            for phase in ("sft", "grpo"):
                args, meta = planner.build_plan("pilot", "40", PLANNER, Path("out"), phase, engine=engine)
                self.assertEqual(planner.batch_options(meta, None, False, False)["engine"], engine)
                self.assertEqual(meta["engine"], engine)
                if phase == "sft":
                    self.assertNotIn("use_vllm", args)
                if engine == "transformers" and phase == "grpo":
                    self.assertEqual(args["use_vllm"], "false")
                    self.assertFalse(planner.CONFIG["vllm"].keys() & args.keys())
                with self.assertRaisesRegex(ValueError, "Resume mismatch: engine"):
                    other = "transformers" if engine == "vllm" else "vllm"
                    planner.batch_options(meta, None, False, False, engine=other)

    def test_plugin_filter_is_scoped_to_vllm(self):
        with patch.dict(os.environ, {"VLLM_PLUGINS": "custom,swift_uembed"}):
            for engine in ENGINES:
                args, meta = planner.build_plan("smoke", "40", PLANNER, Path("out"), "grpo", engine=engine)
                with patch("rlmtc.train.runner.subprocess.run") as call:
                    runner.launch_phase("grpo", args, meta, False)
                self.assertEqual(
                    call.call_args.kwargs["env"]["VLLM_PLUGINS"],
                    "custom" if engine == "vllm" else "custom,swift_uembed",
                )
            self.assertEqual(os.environ["VLLM_PLUGINS"], "custom,swift_uembed")

    def test_isolated_full_preserves_question_count(self):
        for micro in (1, 2, 4):
            args, meta = planner.build_plan(
                "full", "40", PLANNER, Path("out"), "grpo",
                micro_batch=micro, isolated_size=3888,
            )
            self.assertEqual(meta["steps"], 486)
            self.assertEqual(args["max_steps"], 486)
            self.assertEqual(meta["training"]["max_steps"], 486)

    def test_batch_options(self):
        for micro, size in ((1, 8), (2, 8), (4, 16)):
            for retry in (False, True):
                args, meta = planner.build_plan(
                    "full", "40", PLANNER, Path("out"), "grpo",
                    micro_batch=micro, resample=retry,
                )
                self.assertEqual(args["generation_batch_size"], 8 if retry else size)
                self.assertEqual(args["gradient_accumulation_steps"] * micro, 64)
                self.assertEqual("dynamic_sample" in args, retry)
                self.assertEqual(planner.batch_options(meta, None, False, False)["micro_batch"], micro)
        with self.assertRaisesRegex(ValueError, "Resume mismatch"):
            planner.batch_options(meta, 1, False, False)

    def test_grpo_scaling_and_resume(self):
        overrides = planner.grpo_overrides("pilot", 8, 64, 100)
        for phase, kind in (("sft", SftArguments), ("grpo", RLHFArguments)):
            args, meta = planner.build_plan("pilot", "40", PLANNER, Path("out"), phase, overrides=overrides)
            cli = HfArgumentParser(DataClassType(kind)).parse_args(planner.build_command(phase, args)[2:])
            if phase == "sft":
                self.assertEqual((cli.per_device_train_batch_size, cli.lora_rank, meta["steps"]), (4, 32, 125))
            else:
                self.assertEqual((cli.lora_rank, cli.lora_alpha), (64, 128))
                self.assertEqual((cli.max_steps, cli.generation_batch_size), (100, 16))
                self.assertEqual((cli.per_device_train_batch_size, cli.gradient_accumulation_steps), (8, 8))
                self.assertEqual(meta["training"]["max_steps"], 100)
            restored = planner.batch_options(meta, None, False, False)
            self.assertEqual(restored["micro_batch"], 4)
            self.assertEqual(restored["overrides"], overrides)
            with self.assertRaisesRegex(ValueError, "Resume mismatch"):
                planner.batch_options(meta, None, False, False, {"grpo_rank": 32})
        retry, _ = planner.build_plan("pilot", "40", PLANNER, Path("out"), "grpo", resample=True, overrides=overrides)
        self.assertEqual(retry["generation_batch_size"], 8)

    def test_from_base_and_grpo_lr_beta_overrides(self):
        overrides = planner.grpo_overrides("pilot", pilot_steps=30, grpo_lr="1e-5", grpo_beta="0.001")
        args, meta = planner.build_plan("pilot", "40", PLANNER, Path("out"), "grpo", overrides=overrides)
        self.assertEqual(meta["steps"], 30)
        self.assertEqual(args["learning_rate"], "1e-5")
        self.assertEqual(args["beta"], "0.001")
        for bad in (
            {"grpo_lr": "0"},
            {"grpo_lr": "-1e-5"},
            {"grpo_lr": "1e-2"},
            {"grpo_lr": "nan"},
            {"grpo_beta": "-0.1"},
            {"grpo_beta": "1.5"},
            {"grpo_beta": "inf"},
        ):
            with self.assertRaises(ValueError):
                planner.grpo_overrides("pilot", **bad)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text(
                '{"model_type":"qwen3_vl","text_config":{"hidden_size":2560,"num_hidden_layers":36}}'
            )
            (model / "model.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                runner.run_pipeline("pilot", "40", model, root / "bad", root, isolate_sft=True, from_base=True)
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                runner.run_pipeline(
                    "pilot", "40", model, root / "bad", root, init_from_sft=root / "sft", from_base=True
                )
            with patch("rlmtc.train.runner.launch_phase") as launch:
                runner.run_pipeline(
                    "pilot", "40", model, root / "r1zero", root,
                    preview=True, resample=True, overrides=overrides, from_base=True,
                )
                launch.assert_called_once()
                phase, launch_args, launch_meta, preview = launch.call_args.args
                self.assertEqual((phase, preview), ("grpo", True))
                self.assertEqual(launch_args["model"], model)
                self.assertEqual(launch_args["max_steps"], 30)
                self.assertEqual(launch_args["learning_rate"], "1e-5")
                self.assertEqual(launch_args["beta"], "0.001")
                self.assertTrue(launch_meta["from_base"])
                self.assertIsNone(launch_meta["sft_checkpoint"])
                self.assertIsNone(launch_meta["sft_training"])

    def test_swanlab_names(self):
        cfg = planner.CONFIG
        for stage, tier, phase in product(cfg["stages"], cfg["hardware"], ("sft", "grpo")):
            run = Path(f"outputs/{stage}/4b-1x{tier}-abc_d123")
            args, meta = planner.build_plan(stage, tier, PLANNER, run, phase)
            for name in ("", " baseline "):
                expected = f"{run.name}-{phase}"
                with (
                    patch.dict(os.environ, {"SWANLAB_EXPERIMENT_NAME": name}),
                    patch("rlmtc.train.runner.subprocess.run") as call,
                ):
                    runner.launch_phase(phase, args, meta, False)
                    env = call.call_args.kwargs["env"]
                    self.assertEqual(env["SWANLAB_EXPERIMENT_NAME"], expected)
                    self.assertEqual(os.environ["SWANLAB_EXPERIMENT_NAME"], name)

    def test_portable_training_paths(self):
        with TemporaryDirectory() as tmp, patch("rlmtc.train.planner.QUOTAS", {"box": 1}):
            root = Path(tmp)
            prepared = root / "prepared"
            (root / "grpo.jsonl").write_text(
                "".join(
                    json.dumps({"images": ["images/a.png"], "record_id": i}) + "\n"
                    for i in range(4920)
                )
            )
            (root / "manifest.jsonl").write_text('{"image":"images/a.png","action":"box"}')
            (root / "sft.jsonl").write_text('{"images":["images/a.png","edits/b.png"]}')
            self.assertEqual(planner.prepare_data(root, prepared, "grpo", False), 1)
            sft = json.loads((prepared / "sft.jsonl").read_text())
            grpo = json.loads((prepared / "grpo.jsonl").read_text().splitlines()[0])
            self.assertEqual(sft["images"], [str(root / "images/a.png"), str(root / "edits/b.png")])
            self.assertEqual(grpo["images"], [str(root / "images/a.png")])
            (root / "grpo.jsonl").write_text('{"images":["../a.png"],"record_id":1}')
            with self.assertRaisesRegex(ValueError, "Invalid training image"):
                planner.prepare_data(root, prepared, "grpo", False)

    def test_selection(self):
        self.assertEqual([planner.tier_for(x) for x in (39.5, 47)], ["40", "48"])
        for value in ("0", "2", "GPU-abc", "MIG-abc"):
            self.assertEqual(planner.gpu_id(value), value)
        for value in ("0,1", "", "-1", "01", "GPU-abc,0"):
            self.assertRaises(ValueError, planner.gpu_id, value)
        self.assertRaises(ValueError, planner.tier_for, 24)
        with self.assertRaisesRegex(ValueError, "inference-only"):
            planner.build_plan("full", "48", "models/Qwen3-VL-8B-Instruct", Path("out"), "sft")

    def test_isolate_images(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            manifest = data / "manifest.jsonl"
            manifest.write_text('{"image":"a.png"}')
            path = data / "grpo.jsonl"
            rows = [{"images": [str(data / (name + ".png"))]} for name in "aabcdefghij"]
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(planner.filter_grpo(data, data, manifest, fingerprint(manifest), 8), (16, 7))
            self.assertNotIn("a.png", path.read_text())
            self.assertEqual(len(set(path.read_text().splitlines())), 9)

    def test_handoff(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text(
                '{"model_type":"qwen3_vl","text_config":{"hidden_size":2560,"num_hidden_layers":36}}'
            )
            (model / "model.safetensors").touch()
            for name in ("sft", "grpo"):
                (root / f"{name}.jsonl").touch()

            def demos(data, dest, split, smoke, imported_examples):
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
                    json.dumps({"global_step": meta["steps"], "max_steps": meta["steps"]})
                )
                for name in RESUME_FILES:
                    if not (path / name).exists():
                        (path / name).write_bytes(b"test")
                mark_saved(path)

            def complete(folder):
                for name in RESUME_FILES:
                    if name != "trainer_state.json":
                        (folder / name).write_bytes(b"test")
                mark_saved(folder)

            with (
                patch("rlmtc.train.runner.prepare_data", demos),
                patch("rlmtc.train.runner.merge_sft") as merge,
                patch("rlmtc.train.runner.launch_phase", run),
            ):
                runner.run_pipeline("smoke", "48", model, root / "first", root)
                parent = root / "first/sft/checkpoint-2"
                merged = root / "first/sft/merged"
                self.assertEqual([phase for phase, _ in calls], ["sft", "grpo"])
                self.assertEqual(merge.call_args.args[:3], (model, parent, merged))
                self.assertEqual(calls[-1][1]["model"], merged)
                self.assertNotIn("adapters", calls[-1][1])
                self.assertNotIn("resume_from_checkpoint", calls[-1][1])

                calls.clear()
                runner.run_pipeline("smoke", "48", model, root / "handoff", root, parent)
                self.assertEqual([phase for phase, _ in calls], ["grpo"])
                self.assertEqual(calls[0][1]["model"], root / "handoff/sft/merged")
                self.assertNotIn("adapters", calls[0][1])

                finished = root / "first/grpo/checkpoint-4"
                with self.assertRaisesRegex(ValueError, "already completed"):
                    runner.run_pipeline("smoke", "48", model, root / "finished", root, finished)

                ckpt = root / "first/grpo/checkpoint-2"
                ckpt.mkdir()
                (ckpt / "trainer_state.json").write_text('{"global_step":2,"max_steps":4}')
                mid = root / "first/sft/checkpoint-1"
                mid.mkdir()
                (mid / "trainer_state.json").write_text('{"global_step":1,"max_steps":2}')
                with self.assertRaisesRegex(ValueError, "Incomplete training checkpoint"):
                    runner.run_pipeline("smoke", "48", model, root / "bad", root, mid)

                complete(ckpt)
                complete(mid)
                calls.clear()
                runner.run_pipeline("smoke", "48", model, root / "partial", root, mid)
                self.assertEqual([phase for phase, _ in calls], ["sft", "grpo"])
                self.assertEqual(calls[0][1]["resume_from_checkpoint"], mid)
                self.assertEqual(calls[1][1]["model"], root / "partial/sft/merged")

                calls.clear()
                runner.run_pipeline("smoke", "48", model, root / "second", root, ckpt)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1]["resume_from_checkpoint"], ckpt)
                self.assertEqual(calls[0][1]["model"], root / "second/sft/merged")

                with self.assertRaisesRegex(ValueError, "completed SFT"):
                    runner.run_pipeline("smoke", "48", model, root / "bad", root, init_from_sft=mid)
                with self.assertRaisesRegex(ValueError, "Choose"):
                    runner.run_pipeline("smoke", "48", model, root / "bad", root, ckpt, init_from_sft=parent)

                calls.clear()
                with patch.dict(planner.CONFIG["sft"], learning_rate="3e-5"):
                    runner.run_pipeline(
                        "smoke", "48", model, root / "new", root, init_from_sft=parent,
                        overrides=planner.grpo_overrides("smoke", 8, 64),
                    )
                self.assertEqual([phase for phase, _ in calls], ["grpo"])
                imported = json.loads((root / "new/grpo/profile.json").read_text())
                self.assertEqual(imported["sft_training"]["learning_rate"], "1e-5")
                self.assertTrue(imported["init_from_sft"])
                self.assertEqual(imported["training"]["lora_rank"], 64)
                self.assertEqual(imported["training"]["lora_alpha"], 128)
                self.assertEqual(imported["training"]["per_device_train_batch_size"], "8")
                self.assertEqual(imported["training"]["gradient_accumulation_steps"], 4)
                self.assertEqual(imported["training"]["generation_batch_size"], 16)

                new_mid = root / "new/grpo/checkpoint-2"
                new_mid.mkdir()
                (new_mid / "trainer_state.json").write_text('{"global_step":2,"max_steps":4}')
                complete(new_mid)
                runner.run_pipeline("smoke", "48", model, root / "again", root, new_mid)
                self.assertEqual(calls[-1][1]["resume_from_checkpoint"], new_mid)
                self.assertEqual(calls[-1][1]["lora_rank"], 64)

                (parent / "adapter_model.safetensors").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "sft_identity"):
                    runner.run_pipeline("smoke", "48", model, root / "changed", root, new_mid)
                with self.assertRaisesRegex(ValueError, "sft_identity"):
                    runner.run_pipeline("smoke", "48", model, root / "third", root, ckpt)
