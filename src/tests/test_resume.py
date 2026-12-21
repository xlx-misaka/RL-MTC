"""CPU regression tests for partial evaluation runs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from src.evaluation import single as evaluation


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
                "--out",
                str(out),
            ]
            with patch("src.evaluation.single.load_generator") as load, patch("sys.argv", cli):
                cli.extend(["--stop-after", "1"])
                load.return_value.side_effect = [["5"]]
                evaluation.main()
                self.assertEqual(len(out.read_text().splitlines()), 1)
                manifest = json.loads((root / "predictions.jsonl.config.json").read_bytes())
                self.assertNotIn("stop_after", manifest)
                cli[-2:] = ["--resume"]
                load.return_value.side_effect = [RuntimeError("interrupted")]
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    evaluation.main()
                self.assertEqual(len(out.read_text().splitlines()), 1)

                load.return_value.side_effect = [["5"]]
                evaluation.main()
                self.assertEqual(
                    [json.loads(line)["id"] for line in out.read_text().splitlines()],
                    [0, 1],
                )
                load.reset_mock()
                evaluation.main()
                load.assert_not_called()
                cli.extend(["--stop-after", "1"])
                evaluation.main()
                load.assert_not_called()
                self.assertEqual(len(out.read_text().splitlines()), 2)
                cli.remove("--direct")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    evaluation.main()
                cli.append("--direct")
                source.write_text(source.read_text().replace("value?", "changed?"))
                with self.assertRaisesRegex(ValueError, "split_sha256"):
                    evaluation.main()
                load.assert_not_called()
