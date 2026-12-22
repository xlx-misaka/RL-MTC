"""CPU regression tests for partial evaluation resume and Conv3d patching."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

from PIL import Image

from rlmtc.eval import inference, single


class Resume(TestCase):
    def test_only_missing_predictions_are_generated(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (8, 8), "white").save(root / "test.png")
            source = root / "sample.jsonl"
            record = {
                "images": ["test.png"],
                "source": "test",
                "solution": "5",
                "messages": [{"content": "<image>value?"}],
                "metadata": {"type": "table", "columns_bbox": {}, "row_starters": {}},
            }
            source.write_text(
                "".join(json.dumps({**record, "id": i}) + "\n" for i in range(2))
            )
            out = root / "predictions.jsonl"
            cli = [
                "eval",
                "--direct",
                "--data",
                tmp,
                "--split",
                "sample",
                "--batch-size",
                "1",
                "--out",
                str(out),
            ]
            with patch("rlmtc.eval.single.load_generator") as load, patch("sys.argv", cli):
                cli.extend(["--stop-after", "1"])
                load.return_value.side_effect = [["5"]]
                single.main()
                self.assertEqual(len(out.read_text().splitlines()), 1)
                manifest = json.loads((root / "predictions.jsonl.config.json").read_bytes())
                self.assertNotIn("stop_after", manifest)
                self.assertEqual(manifest["image_tokens"], 768)
                cli[-2:] = ["--resume"]
                load.return_value.side_effect = [RuntimeError("interrupted")]
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    single.main()
                self.assertEqual(len(out.read_text().splitlines()), 1)

                load.return_value.side_effect = [["5"]]
                single.main()
                self.assertEqual(
                    [json.loads(line)["id"] for line in out.read_text().splitlines()],
                    [0, 1],
                )
                load.reset_mock()
                single.main()
                load.assert_not_called()
                cli.extend(["--stop-after", "1"])
                single.main()
                load.assert_not_called()
                self.assertEqual(len(out.read_text().splitlines()), 2)
                cli.remove("--direct")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    single.main()
                cli.append("--direct")
                source.write_text(source.read_text().replace("value?", "changed?"))
                with self.assertRaisesRegex(ValueError, "split_sha256"):
                    single.main()
                load.assert_not_called()


class VisionConv3dPatch(TestCase):
    def test_patch_vision_conv3d_matches_and_uses_linear_path(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = nn.Conv3d(
                    3, 16, kernel_size=(2, 4, 4), stride=(2, 4, 4), bias=True
                )
                self.other = nn.Conv3d(
                    3, 8, kernel_size=(2, 4, 4), stride=(1, 1, 1), bias=True
                )

        torch.manual_seed(0)
        net = _Net()
        x_exact = torch.randn(5, 3, 2, 4, 4)
        x_large = torch.randn(2, 3, 4, 8, 8)
        with torch.no_grad():
            ref_exact = net.patch(x_exact)
            ref_large = net.patch(x_large)

        # Wrap pre-patch forward so the fallback check is independent of swift's global Conv3d patch.
        orig_spy = MagicMock(wraps=net.patch.forward)
        net.patch.forward = orig_spy

        self.assertEqual(inference.patch_vision_conv3d(net), 1)
        self.assertEqual(inference.patch_vision_conv3d(net), 0)
        self.assertTrue(hasattr(net.patch, "_orig_conv3d_forward"))
        self.assertFalse(hasattr(net.other, "_orig_conv3d_forward"))

        with torch.no_grad():
            with patch("torch.nn.functional.linear", wraps=F.linear) as linear_spy:
                out_exact = net.patch(x_exact)
                self.assertEqual(linear_spy.call_count, 1)
                self.assertEqual(orig_spy.call_count, 0)
            out_large = net.patch(x_large)
            self.assertEqual(orig_spy.call_count, 1)

        torch.testing.assert_close(out_exact, ref_exact, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_large, ref_large, atol=1e-5, rtol=1e-5)
