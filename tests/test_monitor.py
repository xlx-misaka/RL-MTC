"""Exercise the installed trainer callbacks and SwanLab SDK without network or GPU."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from swift.callbacks import callbacks_map
from swift.trainers.patcher import PrinterCallbackNew
from transformers import Trainer, TrainingArguments

from train.refocus_plugin import TrainingMonitor


def main():
    assert callbacks_map["rlmtc_monitor"] is TrainingMonitor
    with (
        TemporaryDirectory() as temp,
        patch.dict(
            os.environ,
            {
                "SWANLAB_MODE": "offline",
                "SWANLAB_PROJECT_NAME": "RL-MTC",
                "SWANLAB_EXPERIMENT_NAME": "offline-test",
                "RLMTC_PROFILE": json.dumps({"profile": "sft-grpo-1x40", "gpus": 1}),
            },
        ),
    ):
        output = Path(temp)
        args = TrainingArguments(
            output_dir=temp, use_cpu=True, disable_tqdm=True, report_to="none"
        )
        trainer = Trainer(model=torch.nn.Linear(1, 1), args=args)
        monitor = TrainingMonitor(args, trainer)
        trainer.add_callback(monitor)
        handler = trainer.callback_handler
        state = trainer.state
        state.is_world_process_zero = False
        monitor.on_train_begin(args, state, trainer.control)
        assert not (output / "profile.json").exists()
        state.is_world_process_zero = True
        state.max_steps = 50
        state.global_step = 25
        params = (args, state, trainer.control)
        handler.on_init_end(*params)
        assert not any(isinstance(c, PrinterCallbackNew) for c in handler.callbacks)
        handler.on_train_begin(*params)
        assert json.loads((output / "profile.json").read_text())["gpus"] == 1
        assert monitor.run is not None and monitor.run.config["gpus"] == 1
        state.global_step += 1
        handler.on_log(
            *params,
            logs={
                "loss": 0.012,
                "reward": 0.625,
                "num_turns": 1.25,
                "tool/box_rate": 0.25,
                "kl": 0.004,
                "learning_rate": 5e-6,
            },
        )
        handler.on_log(*params, logs={"train_runtime": 1.0})
        handler.on_train_end(*params)
        rows = (output / "logging.jsonl").read_text().splitlines()
        assert len(rows) == 2 and json.loads(rows[0])["tool_rate"] == 0.25
        summary = json.loads((output / "summary.json").read_text())
        assert summary["reward"] == 0.625 and summary["global_step"] == 26
        assert summary["run_id"] == monitor.run.id
        history = next((output / "swanlog").rglob("*.swanlab")).read_bytes()
        assert b"train/reward" in history and b"train/tool_rate" in history
        assert b"tool/box_rate" in history
        print("Offline SwanLab history and summary OK")


if __name__ == "__main__":
    main()
