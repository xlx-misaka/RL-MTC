"""Offline training identity, pinned download and validation-selection tests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from train.checkpoint import model_identity, validate_resume
from train.download_4b import download
from train.launch import plan
from train.validate import validate


class Integrity(TestCase):
    def test_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "checkpoint-50"
            ckpt.mkdir()
            (ckpt / "trainer_state.json").write_text("{}")
            weights = root / "model.safetensors"
            weights.write_bytes(b"versionA")
            _, meta = plan("full", "grpo", "80", 1, "vllm", {})
            meta["base_model"] = model_identity(root)
            meta["data_sha256"] = "dataset"
            (root / "profile.json").write_text(json.dumps(meta))
            validate_resume(ckpt, {**meta, "runtime": {"vllm_max_num_seqs": 2}})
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
                    ValueError, key, validate_resume, ckpt, {**meta, key: "old"}, True
                )
            (root / "profile.json").write_text("{}")
            self.assertRaisesRegex(
                ValueError, "Incomplete", validate_resume, ckpt, meta
            )
            validate_resume(ckpt, meta, True)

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

            with patch("train.validate.subprocess.run", side_effect=fake_eval):
                report = validate(root, root, root)
            self.assertEqual(report["best"]["step"], 200)
            self.assertEqual([r["step"] for r in report["scores"]], [100, 200, 225])
