"""Exercise the installed trainer callbacks and SwanLab SDK without network or GPU."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, create_autospec, patch

import swanlab

import torch
from swift.callbacks import callbacks_map
from swift.trainers.patcher import PrinterCallbackNew
from transformers import Trainer, TrainerControl, TrainerState, TrainingArguments

from src.train.checkpoint import RESUME_FILES, latest_saved
from src.train.refocus_plugin import ReFocusReward, TrainingMonitor


def callback_inputs(output, max_steps=1):
    args = TrainingArguments(output_dir=str(output), use_cpu=True, disable_tqdm=True, report_to="none")
    return args, TrainerState(max_steps=max_steps, is_world_process_zero=True), TrainerControl()


class TrackingFailures(TestCase):
    def exercise(self, init):
        with TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"SWANLAB_MODE": "online", "RLMTC_PROFILE": "{}"}
        ), patch("swanlab.init", side_effect=init):
            monitor = TrainingMonitor(None, SimpleNamespace())
            args, state, control = callback_inputs(tmp)
            monitor.on_train_begin(args, state, control, model=torch.nn.Linear(1, 1))
            state.global_step = 1
            monitor.on_log(args, state, control, logs={"loss": 0.125})
            monitor.on_train_end(args, state, control)
            self.assertEqual(json.loads((Path(tmp) / "logging.jsonl").read_text())["loss"], 0.125)
            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["global_step"], 1)
            if summary["swanlab_mode"] == "offline":
                history = next((Path(tmp) / "swanlog").rglob("*.swanlab"))
                self.assertIn(b"train/loss", history.read_bytes())
                saved = json.loads((Path(tmp) / "swanlab.json").read_text())
                self.assertEqual(saved["run_id"], summary["run_id"])
                self.assertEqual(Path(saved["swanlab_dir"]), history.parent)
            return summary

    def test_bounded_resampling(self):
        from swift.rl_core.data import GRPOSample
        from swift.rlhf_trainers.grpo_trainer import GRPOTrainer

        def samples(answers):
            return [GRPOSample(messages=[{"role": "assistant", "content": a}]) for a in answers]

        def answers_of(batch):
            return [sample.messages[-1]["content"] for sample in batch]

        for first, retry, expected, generated in (
            (["1", "0"], [], ["1", "0"], 1),
            (["1", "1"], ["1", "0"], ["1", "0"], 2),
            (["1", "1"], ["0", "0"], ["1", "1"], 2),
        ):
            scorer = ReFocusReward()
            trainer = create_autospec(GRPOTrainer, instance=True)
            trainer.accelerator = SimpleNamespace(num_processes=1, is_main_process=True)
            trainer.args = SimpleNamespace(generation_batch_size=2, report_to=[])
            trainer.num_generations = 2
            trainer.max_resample_times = 1
            trainer.reward_funcs = [scorer]
            trainer.dynamic_sample = True
            trainer.model = SimpleNamespace(training=True)
            trainer.dynamic_resample_iterator = iter([samples(retry)])
            trainer._rollout_samples.side_effect = lambda batch: batch
            trainer._compute_rewards_per_func.side_effect = (
                lambda batch, fn=scorer: torch.tensor(fn(answers_of(batch), ["1", "1"]))
            )
            scorer.install_resampling(trainer)
            selected = GRPOTrainer._score_completions(trainer, samples(first))
            self.assertEqual(answers_of(selected), expected)
            self.assertEqual(trainer._rewards_per_func.tolist(), list(map(float, expected)))
            metrics = scorer.pop_tool_metrics(None)
            self.assertEqual(metrics["group/generated_count"], generated)
            self.assertEqual(metrics["group/count"], 1)

    def test_format_is_separate_from_reward(self):
        scorer = ReFocusReward()
        scores = scorer(['{"tool":"box","ids":["X1"]} <answer>1</answer>',
                         "1", "<answer>1</answer>"], ["1"] * 3)
        self.assertEqual(scores, [1, 1, 1])
        self.assertAlmostEqual(scorer.pop_tool_metrics(None)["tool/format_rate"], 1/3)

    def test_two_prompt_generation_batch(self):
        scorer = ReFocusReward()
        scorer(["1"] * 15 + ["0"], ["1"] * 16, record_id=["a"] * 8 + ["b"] * 8)
        metrics = scorer.pop_tool_metrics(None)
        self.assertEqual(metrics["group/count"], 2)
        self.assertEqual(metrics["group/effective_count"], 1)

    def test_group_logging(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"SWANLAB_MODE": "disabled"}):
            scorer = ReFocusReward()
            monitor = TrainingMonitor(None, SimpleNamespace(reward_funcs=[scorer], accelerator=None))
            args, state, control = callback_inputs(tmp, 3)
            monitor.on_train_begin(args, state, control, model=torch.nn.Linear(1, 1))
            edit = {
                "action": "box",
                "region_ids": ["X1"],
                "first_turn": '{"tool":"box","ids":["X1"]}',
                "images": [b"excluded"],
            }
            for step, answers in enumerate((["1", "0"], ["1", "1"]), 1):
                scorer(answers, ["1", "1"], rollout_infos=[{}, edit], record_id=["a", "a"])
                state.global_step = step
                monitor.on_log(args, state, control, logs={"loss": 0.1})
            scorer(["1", '{"to'], ["1", "1"], rollout_infos=[{}, {}], record_id=["b", "b"])
            state.global_step = 3
            monitor.on_log(args, state, control, logs={"loss": 0.1})
            monitor.on_train_end(args, state, control)
            groups = [json.loads(line) for line in (Path(tmp) / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([g["step"] for g in groups], [1, 2, 3])
            self.assertEqual(groups[0]["samples"][1]["ids"], ["X1"])
            self.assertEqual(
                groups[0]["samples"][1]["first_turn"], '{"tool":"box","ids":["X1"]}'
            )
            self.assertEqual(groups[2]["samples"][1]["action"], "invalid")
            self.assertAlmostEqual(float(monitor.summary["overall_effective_rate"]), 2 / 3)
            self.assertEqual(monitor.summary["group/zero_signal_steps"], 1)
            self.assertEqual(monitor.summary["generated_groups"], 3)
            self.assertGreater(float(monitor.summary["group/generated_per_hour"]), 0)
            self.assertEqual(monitor.summary["overall_paired_gain"], -0.5)
            self.assertFalse(scorer.groups)

    def test_on_log_handles_none_reward_funcs(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"SWANLAB_MODE": "disabled"}):
            monitor = TrainingMonitor(None, SimpleNamespace(reward_funcs=None))
            args, state, control = callback_inputs(tmp)
            monitor.on_train_begin(args, state, control, model=torch.nn.Linear(1, 1))
            state.global_step = 1
            monitor.on_log(args, state, control, logs={"loss": 0.25})
            self.assertEqual(monitor.summary["loss"], 0.25)

    def test_save_notifies_volume(self):
        job = "f" * 32
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "pilot"
            signal = Path(tmp) / "commit"
            monitor = TrainingMonitor(None, None)
            monitor.output = base / f"4b-1x40-{job}-test" / "sft"
            folder = monitor.output / "checkpoint-32"
            folder.mkdir(parents=True)
            (monitor.output / "profile.json").write_text(
                '{"stage":"pilot","phase":"sft","steps":63,"memory_tier":40}'
            )
            for name in RESUME_FILES:
                (folder / name).write_bytes(b"ok")
            (folder / "trainer_state.json").write_text('{"global_step":32,"max_steps":63}')
            args, state, control = callback_inputs(folder.parent, 63)
            state.global_step = 32
            with patch.dict(os.environ, {"RLMTC_JOB_ID": job, "RLMTC_COMMIT_FILE": str(signal)}):
                monitor.on_save(args, state, control)
            self.assertTrue(signal.exists())
            self.assertEqual(latest_saved(base, job)[0], folder)

    def test_gateway_failure_uses_real_offline_sdk(self):
        real_init = swanlab.init
        attempts = []

        def init(**options):
            attempts.append(options["mode"])
            self.assertEqual(options["on_online_error"], "offline")
            if options["mode"] == "online":
                raise RuntimeError("API Request Failed: HTTP 522")
            return real_init(**options)

        self.assertEqual(self.exercise(init)["swanlab_mode"], "offline")
        self.assertEqual(attempts, ["online", "offline"])

    def test_jsonl_if_both_modes_fail(self):
        self.assertEqual(self.exercise(RuntimeError("unavailable"))["swanlab_mode"], "jsonl")

    def test_log_and_finish_failure(self):
        run = Mock(mode="online", id="test", url="test")
        run.log.side_effect = ConnectionError()
        run.finish.side_effect = ConnectionError()
        self.assertEqual(self.exercise([run])["swanlab_log_failed"], 1)
        run.finish.assert_called_once()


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
        assert monitor.run.config["max_steps"] == 50
        state.global_step += 1
        handler.on_log(
            *params,
            logs={
                "loss": 0.00000123456789,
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
        assert summary["loss"] == 0.00000123456789
        assert summary["experiment_name"] == "offline-test"
        assert summary["run_id"] == monitor.run.id
        history = next((output / "swanlog").rglob("*.swanlab")).read_bytes()
        assert b"train/reward" in history and b"train/tool_rate" in history
        assert b"tool/box_rate" in history
        print("Offline SwanLab history and summary OK")


if __name__ == "__main__":
    main()
