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
        ("group/effective_per_hour", "effective/h", ".1f"),
        ("gpu/peak_reserved_ratio", "reserved", ".1%"),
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
        if profile.get("phase") == "grpo" and profile.get("resample"):
            self.trainer.reward_funcs[0].install_resampling(self.trainer)
        profile["platform"] = "modal" if os.getenv("MODAL_TASK_ID") else "local"
        (self.output / "profile.json").write_text(
            json.dumps(profile, indent=2) + "\n", encoding="utf-8"
        )
        self.start_step = state.global_step
        self.summary: dict[str, int | float | str] = {
            "start_step": self.start_step,
            "max_steps": state.max_steps,
        }
        self.summary["experiment_name"] = os.getenv("SWANLAB_EXPERIMENT_NAME") or self.output.name
        self.summary["run_name"] = self.output.parent.name
        self.gpu_bytes = 0
        if profile.get("gpus") == 1:
            import torch
            if torch.cuda.is_available():
                self.gpu_bytes = torch.cuda.get_device_properties(0).total_memory
        mode = os.environ.get("SWANLAB_MODE", "disabled")
        model = kwargs["model"]
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        emit(
            "MODEL",
            f"trainable={trainable:,} / {total:,} ({trainable / total if total else 0.0:.3%})",
        )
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
            name = self.summary["experiment_name"]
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
        self.effective_groups = 0
        self.generated_groups = 0
        self.zero_steps = 0
        self.total_groups = 0
        self.paired_groups = 0
        self.paired_gain_sum = 0.0
        self.start_time = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row = dict(logs)
        if not state.is_world_process_zero:
            return
        for fn in getattr(self.trainer, "reward_funcs", None) or ():
            if hasattr(fn, "pop_tool_metrics"):
                groups = getattr(fn, "groups", [])
                if groups:
                    with (self.output / "trajectories.jsonl").open("a", encoding="utf-8") as log:
                        for index, group in enumerate(groups):
                            item = {"step": state.global_step, "group": index, "samples": group}
                            print(json.dumps(item, ensure_ascii=False), file=log)
                row.update(fn.pop_tool_metrics(self.trainer.accelerator))
        if "group/count" in row:
            self.total_groups += row["group/count"]
            self.effective_groups += row["group/effective_count"]
            elapsed = max(time.time() - self.start_time, 1e-6)
            row["group/effective_per_hour"] = 3600 * self.effective_groups / elapsed
            self.generated_groups += row.get("group/generated_count", row["group/count"])
            self.zero_steps += int(row["group/effective_count"] == 0)
            row["group/zero_signal_steps"] = self.zero_steps
            row["group/generated_per_hour"] = 3600 * self.generated_groups / elapsed
            self.summary["generated_groups"] = self.generated_groups
            self.summary["total_groups"] = self.total_groups
            self.summary["effective_groups"] = self.effective_groups
            self.summary["overall_effective_rate"] = self.effective_groups / self.total_groups
            self.paired_groups += row["tool/paired_count"]
            self.paired_gain_sum += row.get("tool/paired_gain", 0) * row["tool/paired_count"]
            self.summary["paired_groups"] = self.paired_groups
            if self.paired_groups:
                self.summary["overall_paired_gain"] = self.paired_gain_sum / self.paired_groups
        # Exactly one extra turn per successful edit in refocus_one_edit.
        if row.get("num_turns") is not None:
            row["tool_rate"] = row["num_turns"] - 1
        # Swift rounds floats in place. Preserve the trainer's original precision.
        timing = {}
        add_train_message(timing, state, self.start_time, self.start_step)
        row.update(timing)
        if self.gpu_bytes:
            import torch
            row["gpu/peak_reserved_ratio"] = torch.cuda.max_memory_reserved() / self.gpu_bytes
            row["gpu/peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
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
                        k if k.startswith(("tool/", "group/", "gpu/")) else f"train/{k}": v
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
            from src.train.checkpoint import mark_saved, write_adapter_manifest

            write_adapter_manifest(folder, json.loads((self.output / "profile.json").read_bytes()))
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
