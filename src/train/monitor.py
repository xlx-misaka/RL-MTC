"""Rank-zero SFT and GRPO reporting for the pinned ms-swift trainer."""

import json
import math
import os
import time
from pathlib import Path

from swift.trainers.patcher import PrinterCallbackNew, add_train_message
from swift.utils import append_to_jsonl
from transformers import TrainerCallback


def emit(stage, message):
    print(f"[{stage:<5}] {message}", flush=True)


def format_step(step, total, logs):
    fields = [
        ("reward", "reward", ".3f"),
        ("tool_rate", "tools", ".1%"),
        ("frac_reward_zero_std", "zero_std", ".1%"),
        ("completions/clipped_ratio", "clip", ".1%"),
        ("completions/mean_length", "len", ".0f"),
        ("loss", "loss", ".5g"),
        ("kl", "kl", ".4f"),
        ("grad_norm", "grad", ".3f"),
        ("learning_rate", "lr", ".2e"),
        ("memory(GiB)", "GiB", ".1f"),
        ("train_speed(s/it)", "s/it", ".1f"),
        ("remaining_time", "ETA", ""),
    ]
    width = len(str(total))
    parts = [f"{step:>{width}}/{total}  {step / total:>6.1%}"]
    parts.extend(
        f"{label}={logs[key]:{fmt}}"
        for key, label, fmt in fields
        if logs.get(key) is not None
    )
    return " | ".join(parts)


class TrainingMonitor(TrainerCallback):
    def __init__(self, args, trainer):
        self.trainer = trainer

    def on_init_end(self, args, state, control, **kwargs):
        # Keep the default flow (including checkpoint scheduling), replace only printing.
        self.trainer.remove_callback(PrinterCallbackNew)

    def on_train_begin(self, args, state, control, **kwargs):
        self.run = None
        if not state.is_world_process_zero:
            return
        if not args.output_dir:
            raise ValueError("Training requires an output directory")
        self.output = Path(args.output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        profile = json.loads(os.getenv("RLMTC_PROFILE", "{}"))
        profile["platform"] = "modal" if os.getenv("MODAL_TASK_ID") else "local"
        (self.output / "profile.json").write_text(
            json.dumps(profile, indent=2) + "\n", encoding="utf-8"
        )
        self.start_step = state.global_step
        self.summary: dict[str, int | float | str] = {
            "start_step": self.start_step,
            "max_steps": state.max_steps,
        }
        mode = os.environ.get("SWANLAB_MODE", "disabled")
        model = kwargs["model"]
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        emit("MODEL", f"trainable={trainable:,} / {total:,} ({trainable / total:.3%})")
        if mode != "disabled":
            import swanlab

            config = {
                key: getattr(args, key, None)
                for key in (
                    "learning_rate",
                    "gradient_accumulation_steps",
                    "per_device_train_batch_size",
                    "num_generations",
                    "seed",
                    "beta",
                    "temperature",
                    "max_completion_length",
                    "save_steps",
                    "generation_batch_size",
                )
            }
            config.update(
                max_steps=state.max_steps,
                trainable_parameters=trainable,
                total_parameters=total,
                start_step=self.start_step,
                model=os.getenv("RLMTC_MODEL"),
                lora_rank=int(os.environ.get("RLMTC_RANK", "32")),
                lora_alpha=int(os.environ.get("RLMTC_ALPHA", "64")),
            )
            config.update(profile)
            settings = swanlab.Settings(
                interactive=False,
                # Batch telemetry on slow links and keep SDK files for replay.
                core=swanlab.Settings.Core(record_interval=15, skip_store=False),
                terminal=swanlab.Settings.Terminal(proxy_type="none"),
                probe=swanlab.Settings.Probe(
                    git=False, runtime=False, requirements=False
                ),
            )
            name = os.getenv("SWANLAB_EXPERIMENT_NAME") or self.output.name
            options = dict(
                project=os.environ.get("SWANLAB_PROJECT_NAME", "RL-MTC"),
                name=name,
                log_dir=str(self.output.resolve() / "swanlog"),
                on_online_error="offline",
                config=config,
                settings=settings,
            )
            # The SDK handles transient failures. Some gateway errors arrive
            # as unclassified RuntimeErrors, so explicitly retry offline too.
            for attempt in (("online", "offline") if mode == "online" else ("offline",)):
                try:
                    self.run = swanlab.init(mode=attempt, **options)
                    break
                except Exception as exc:
                    emit("WARN", f"SwanLab {attempt} init failed ({type(exc).__name__})")
            self.summary["experiment_name"] = name
        if self.run is not None:
            self.summary["swanlab_mode"] = self.run.mode
            self.summary["run_id"] = self.run.id
            self.summary["swanlab_dir"] = str(self.run.dir)
            self.summary["swanlab_project"] = options["project"]
            if self.run.mode == "offline":
                if mode == "online":
                    emit("WARN", "SwanLab unavailable, continuing offline")
                emit("SwanLab", f"offline | swanlab sync {self.run.dir}")
            else:
                emit("SwanLab", self.run.url)
        else:
            self.summary["swanlab_mode"] = "disabled" if mode == "disabled" else "jsonl"
            emit("SwanLab", f"{self.summary['swanlab_mode']} | {self.output / 'logging.jsonl'}")
        # Save the replay information even if this worker never reaches finish().
        if self.run is not None:
            (self.output / "swanlab.json").write_text(
                json.dumps(self.summary, indent=2) + "\n", encoding="utf-8"
            )
        emit("READY", f"step {state.global_step}/{state.max_steps} | {self.output}")
        self.start_time = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row = dict(logs)
        # Reduce once per log across workers, before rank-zero-only I/O.
        for fn in getattr(self.trainer, "reward_funcs", []):
            if hasattr(fn, "pop_tool_metrics"):
                row.update(fn.pop_tool_metrics(self.trainer.accelerator))
        if not state.is_world_process_zero:
            return
        # Exactly one extra turn per successful edit in refocus_one_edit.
        if row.get("num_turns") is not None:
            row["tool_rate"] = row["num_turns"] - 1
        # Swift rounds floats in place. Preserve the trainer's original precision.
        timing = {}
        add_train_message(timing, state, self.start_time, self.start_step)
        row.update(timing)
        append_to_jsonl(str(self.output / "logging.jsonl"), row)
        metrics = {k: v for k, v in row.items() if isinstance(v, (int, float))}
        invalid = [k for k, v in metrics.items() if not math.isfinite(v)]
        if invalid:
            emit("WARN", "Non-finite metrics | " + ", ".join(invalid))
        self.summary["global_step"] = state.global_step
        self.summary.update({k: v for k, v in metrics.items() if k not in invalid})
        if self.run is not None:
            try:
                self.run.log(
                    {
                        k if k.startswith("tool/") else f"train/{k}": v
                        for k, v in metrics.items()
                        if k not in invalid
                    },
                    step=state.global_step,
                )
            except Exception as exc:
                if not self.summary.get("swanlab_log_failed"):
                    emit("WARN", f"SwanLab log failed ({type(exc).__name__}), see logging.jsonl")
                self.summary["swanlab_log_failed"] = 1
        if "train_runtime" not in row:
            emit("TRAIN", format_step(state.global_step, state.max_steps, row))

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            folder = self.output / f"checkpoint-{state.global_step}"
            if os.getenv("RLMTC_JOB_ID"):
                from src.train.checkpoint import mark_saved

                mark_saved(folder)
                if signal := os.getenv("RLMTC_COMMIT_FILE"):
                    Path(signal).touch()
            emit("SAVE", str(folder))

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        path = self.output / "summary.json"
        self.summary["global_step"] = state.global_step
        emit("FINAL", format_step(state.global_step, state.max_steps, self.summary))
        path.write_text(json.dumps(self.summary, indent=2) + "\n", encoding="utf-8")
        if self.run is not None:
            try:
                self.run.finish()
            except Exception as exc:
                self.summary["swanlab_finish_failed"] = 1
                path.write_text(json.dumps(self.summary, indent=2) + "\n", encoding="utf-8")
                emit("WARN", f"SwanLab finish failed ({type(exc).__name__}), see {path}")
        emit(
            "DONE",
            f"{state.global_step}/{state.max_steps} | {time.time() - self.start_time:.1f}s | {path}",
        )
