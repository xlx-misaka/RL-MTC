"""Offline training identity, pinned download and validation-selection tests."""

import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.prep.package import EVAL_SETS, package_data
from src.train.checkpoint import model_identity, validate_resume
from src.weights.download_4b import download
from src.train.launch import plan
from src.evaluation.validate import validate


class Integrity(TestCase):
    def test_data_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "dist/data.tar"
            (root / "images").mkdir()
            for name in ("train", "eval"):
                (root / "images" / name).write_bytes(b"image")
            train = '{"images":["images/train"]}\n'
            test = '{"images":["images/eval"]}\n'
            for split in EVAL_SETS:
                (root / f"{split}.jsonl").write_text(test)
            (root / "pilot_5000.jsonl").write_text(train * 5000)
            smoke = root / "smoke_32.jsonl"
            smoke.write_text(test * 32)
            self.assertRaisesRegex(ValueError, "smoke_32", package_data, target, root)
            smoke.write_text(train * 32)
            package_data(target, root)
            with tarfile.open(target) as tar:
                self.assertEqual(tar.getnames().count("images/train"), 1)
                self.assertIn("images/eval", tar.getnames())
            (root / "chart_val.jsonl").write_text(train)
            self.assertRaisesRegex(ValueError, "overlap", package_data, target, root)

    def test_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "checkpoint-50"
            ckpt.mkdir()
            (ckpt / "trainer_state.json").write_text("{}")
            weights = root / "model.safetensors"
            weights.write_bytes(b"versionA")
            _, meta = plan("full", "48", root, root, "grpo")
            meta["base_model"] = model_identity(root)
            meta["data_sha256"] = "dataset"
            (root / "profile.json").write_text(json.dumps(meta))
            validate_resume(ckpt, meta)
            for key in ("learning_rate", "temperature", "beta", "top_p", "seed"):
                changed = {**meta, "training": {**meta["training"], key: "changed"}}
                self.assertRaisesRegex(ValueError, key, validate_resume, ckpt, changed)
            weights.write_bytes(b"versionB")
            self.assertRaisesRegex(
                ValueError,
                "base_model",
                validate_resume,
                ckpt,
                {**meta, "base_model": model_identity(root)},
            )
            for key in ("reward_sha256", "data_sha256"):
                self.assertRaisesRegex(
                    ValueError, key, validate_resume, ckpt, {**meta, key: "old"}
                )
            (root / "profile.json").write_text("{}")
            self.assertRaisesRegex(
                ValueError, "Incomplete", validate_resume, ckpt, meta
            )

    def test_download(self):
        with (
            TemporaryDirectory() as tmp,
            patch("huggingface_hub.HfApi") as api,
            patch("huggingface_hub.snapshot_download") as fetch,
        ):
            api.return_value.model_info.return_value.sha = "a" * 40
            download(Path(tmp))
            self.assertEqual(fetch.call_args.kwargs["revision"], "a" * 40)
            download(Path(tmp))
            self.assertEqual(
                api.return_value.model_info.call_args.kwargs["revision"], "a" * 40
            )
            api.return_value.model_info.return_value.sha = "b" * 40
            self.assertRaises(ValueError, download, Path(tmp), "new")
            self.assertEqual(fetch.call_count, 2)

    def test_stratified_selection(self):
        from src.evaluation.state import evaluation_rows
        from collections import Counter
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            rows = [{"id": str(i), "source": "h" if i < 323 else "v"} for i in range(813)]
            (data / "chart_val.jsonl").write_text("\n".join(map(json.dumps, rows)))
            sample, _ = evaluation_rows(data, "chart_val", 128)
            self.assertEqual(Counter(r["source"] for r in sample), {"h": 51, "v": 77})
            self.assertEqual(sample, evaluation_rows(data, "chart_val", 128)[0])
            self.assertEqual(rows, evaluation_rows(data, "chart_val", 0)[0])

    def test_protect_sft_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "grpo"
            sft = root / "sft/checkpoint-63"
            sft.mkdir(parents=True)
            (sft / "adapter_model.safetensors").write_bytes(b"sft")
            step = run / "checkpoint-10"
            step.mkdir(parents=True)
            (step / "trainer_state.json").write_text('{"global_step":10,"max_steps":50}')
            (step / "adapter_config.json").write_text("{}")
            (step / "adapter_model.safetensors").write_bytes(b"grpo")
            (run / "profile.json").write_text(json.dumps(dict(
                stage="pilot", phase="grpo", sft_checkpoint=str(sft), image_tokens=768)))
            (root / "chart_val.jsonl").write_text('{"id":"a"}\n{"id":"b"}')
            winner = "sft"
            def generate(cmd, check):
                path = Path(cmd[cmd.index("--out") + 1])
                rows = [dict(id=i, image=i, solution="x", source="chart", tool=None,
                             correct=int(path.stem == winner or (i == "a" and path.stem != "base")))
                        for i in "ab"]
                path.write_text("\n".join(map(json.dumps, rows)))
            with patch("src.evaluation.validate.subprocess.run", side_effect=generate):
                report = validate(run, root, root)
                self.assertEqual(report["best"]["phase"], "sft")
                self.assertEqual(report["scores"][-1]["vs_sft"]["lost"], 1)
                winner = "10"
                report = validate(run, root, root)
                self.assertEqual(report["best"]["phase"], "grpo")
                self.assertEqual(report["recommended"]["phase"], "sft")
                short = validate(run, root, root, prefix=1)
                self.assertEqual(short["scores"][-1]["vs_sft"]["n"], 1)
                folder = run / "validation/chart_val-128"
                self.assertTrue((folder / "summary-prefix1.json").is_file())
                self.assertEqual(json.loads((folder / "summary.json").read_text())["n"], 2)
                with self.assertRaisesRegex(ValueError, "batch boundary"):
                    validate(run, root, root, prefix=1, batch_size=2)
                self.assertRaisesRegex(ValueError, "holdout", validate, run, root, root, split="table_val")

    def test_validate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "profile.json").write_text('{"image_tokens":768}')
            (root / "chart_val.jsonl").write_text('{"id":"A"}\n{"id":"B"}\n')
            for step in (50, 100, 200, 225):
                folder = root / f"checkpoint-{step}"
                folder.mkdir()
                (folder / "trainer_state.json").write_text(
                    json.dumps({"global_step": step, "max_steps": 225})
                )
                (folder / "adapter_config.json").write_text("{}")
                (folder / "adapter_model.safetensors").touch()

            def fake_eval(cmd, check):
                self.assertEqual(cmd[cmd.index("--split") + 1], "chart_val")
                path = Path(cmd[cmd.index("--out") + 1])
                path.write_text(
                    '{"id":"A","correct":1}\n'
                    + json.dumps({"id": "B", "correct": int(path.stem != "100")})
                    + "\n"
                )

            with patch("src.evaluation.validate.subprocess.run", side_effect=fake_eval):
                report = validate(root, root, root)
                (root / "profile.json").write_text('{"image_tokens":768,"stage":"pilot"}')
                pilot = validate(root, root, root)
                all_saved = validate(root, root, root, interval=1, max_new_tokens=96)
                self.assertTrue((root / "validation/chart_val-128-tokens96/summary.json").exists())
                model_dir = root / "model"
                model_dir.mkdir()
                (model_dir / "model.safetensors").write_bytes(b"weights")
                base = model_identity(model_dir)
                (root / "profile.json").write_text(
                    json.dumps(
                        {
                            "image_tokens": 768,
                            "stage": "pilot",
                            "base_model": {
                                "name": "renamed-dir",
                                "revision": "other-rev",
                                "sha256": base["sha256"],
                            },
                        }
                    )
                )
                validate(root, model_dir, root)
                (model_dir / "model.safetensors").write_bytes(b"changed")
                self.assertRaisesRegex(
                    ValueError, "Base model differs", validate, root, model_dir, root
                )
            self.assertEqual([r["step"] for r in pilot["scores"]], [225])
            self.assertEqual([r["step"] for r in all_saved["scores"]], [50, 100, 200, 225])
            self.assertTrue(all(r["tool_rate"] == 0.0 for r in pilot["scores"]))
            self.assertEqual(pilot["best"]["step"], 225)
            self.assertEqual(all_saved["best"]["step"], 50)
            self.assertEqual(report["best"]["step"], 200)
            self.assertEqual([r["step"] for r in report["scores"]], [100, 200, 225])
