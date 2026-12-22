"""Score saved adapters on fixed validation splits with cache reuse."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rlmtc.config import (
    DEFAULT_EVAL_BATCH_SIZE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_VALIDATE_LIMIT,
    PLANNER,
    validate_batch_boundary,
)
from rlmtc.eval.compare import compare
from rlmtc.eval.state import evaluation_rows
from rlmtc.tools.visual import table_holdout_hash
from rlmtc.train.checkpoint import model_identity, sft_weights


def _mean_accuracy(rows: list[dict[str, Any]]) -> float | None:
    return sum(row["correct"] for row in rows) / len(rows) if rows else None


def iter_checkpoints(run_dir: Path, interval: int) -> Iterator[tuple[int, Path]]:
    for path in run_dir.glob("checkpoint-*"):
        step = path.name.removeprefix("checkpoint-")
        if not step.isdecimal() or not (path / "trainer_state.json").is_file():
            continue
        state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        if state.get("global_step") != int(step):
            raise ValueError(f"Wrong trainer state in {path}")
        if int(step) % interval and int(step) != state.get("max_steps"):
            continue
        if (path / "adapter_config.json").is_file() and any(
            (path / f"adapter_model.{ext}").is_file() for ext in ("bin", "safetensors")
        ):
            yield int(step), path


def validate(
    run: str | Path,
    model: str | Path,
    data: str | Path,
    interval: int = 0,
    limit: int = DEFAULT_VALIDATE_LIMIT,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    split: str = "chart_val",
    prefix: int = 0,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    run_dir, model_dir, data_dir = Path(run), Path(model), Path(data)
    profile = json.loads((run_dir / "profile.json").read_text(encoding="utf-8"))
    latest_only = interval == 0 and profile.get("stage") == "pilot"
    if interval == 0:
        interval = 1 if latest_only else 100
    if min(interval, batch_size) < 1 or limit < 0 or max_new_tokens < 1:
        raise ValueError("Invalid validation interval, batch size, limit, or token budget")
    available = sorted(iter_checkpoints(run_dir, interval))
    if latest_only:
        available = available[-1:]
    if not available:
        raise ValueError(
            "No eligible saved adapters. Pass the run directory and check --interval."
        )
    if "base_model" in profile:
        saved_base = profile["base_model"]
        actual_base = model_identity(model_dir)
        if isinstance(saved_base, dict) and "sha256" in saved_base:
            if actual_base["sha256"] != saved_base["sha256"]:
                raise ValueError("Base model differs from training")
        elif actual_base != saved_base:
            raise ValueError("Base model differs from training")
    if split not in ("chart_val", "table_val"):
        raise ValueError("Only validation splits are allowed for selection")
    if split == "table_val":
        if (
            not profile.get("table_val_sha256")
            or profile["table_val_sha256"] != table_holdout_hash(data_dir)
        ):
            raise ValueError("Cannot verify table holdout for this training run")
    records, _ = evaluation_rows(data_dir, split, limit)
    validate_batch_boundary(prefix, len(records), batch_size)
    ids = [row["id"] for row in records[: prefix or None]]
    suffix = "" if max_new_tokens == DEFAULT_MAX_NEW_TOKENS else f"-tokens{max_new_tokens}"
    output_dir = run_dir / "validation" / f"{split}-{limit or 'all'}{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[str, int | None, Path | None]] = []
    from_base = bool(profile.get("phase") == "grpo" and profile.get("from_base"))
    if from_base:
        candidates.append(("base", None, None))
        baseline_phase, baseline_key, baseline_name = "base", "vs_base", "base.jsonl"
    else:
        baseline_phase, baseline_key, baseline_name = "sft", "vs_sft", "sft.jsonl"
        if profile.get("phase") == "grpo":
            sft = Path(profile["sft_checkpoint"])
            local = run_dir.parent / "sft" / sft.name
            if not sft.exists():
                sft = local
            if not (sft / "adapter_model.safetensors").is_file():
                raise ValueError(f"Missing SFT baseline: {sft}")
            if profile.get("sft_identity") and sft_weights(sft) != profile["sft_identity"]:
                raise ValueError("SFT baseline differs from GRPO parent")
            candidates.extend([("base", None, None), ("sft", None, sft)])
    candidates.extend(
        (profile.get("phase", "grpo"), step, path) for step, path in available
    )
    scores: list[dict[str, Any]] = []
    baseline: list[dict[str, Any]] | None = None
    print(f"[PLAN ] {len(candidates)} models x {len(ids)} questions before cache reuse", flush=True)
    for index, (phase, step, adapter) in enumerate(candidates, 1):
        print(f"[MODEL] {index}/{len(candidates)} {phase} {step or ''}", flush=True)
        path = output_dir / f"{step if step is not None else phase}.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rlmtc.eval.single",
                "--split",
                split,
                "--model",
                str(model_dir),
                *(["--adapter", str(adapter)] if adapter else []),
                "--data",
                str(data_dir),
                "--limit",
                str(limit),
                "--batch-size",
                str(batch_size),
                "--image-tokens",
                str(profile["image_tokens"]),
                "--max-new-tokens",
                str(max_new_tokens),
                "--stop-after",
                str(prefix),
                "--resume",
                "--out",
                str(path),
            ],
            check=True,
        )
        rows = list(map(json.loads, path.read_bytes().splitlines()[: prefix or None]))
        if [row["id"] for row in rows] != ids or any(row["correct"] not in (0, 1) for row in rows):
            raise ValueError(f"Incomplete or invalid validation: {path}")
        edited = [row for row in rows if row.get("tool")]
        score: dict[str, Any] = {
            "phase": phase,
            "step": step,
            "adapter": adapter.name if adapter else None,
            "path": str(adapter or model_dir),
            "accuracy": _mean_accuracy(rows),
            "tool_rate": len(edited) / len(rows),
            "edited_accuracy": _mean_accuracy(edited),
            "by_source": {
                key: _mean_accuracy([row for row in rows if row.get("source") == key])
                for key in sorted({row["source"] for row in rows if "source" in row})
            },
        }
        if phase == baseline_phase and step is None:
            baseline = rows
        if baseline is not None and phase == "grpo":
            score[baseline_key] = compare(output_dir / baseline_name, path, limit=prefix or None)
            pairs = [(a["correct"], b["correct"]) for a, b in zip(baseline, rows, strict=True)]
            score[baseline_key].update(gained=pairs.count((0, 1)), lost=pairs.count((1, 0)))
        scores.append(score)
    best = max(scores, key=lambda row: row["accuracy"])
    recommended = best
    if baseline_key in best and best[baseline_key]["ci95_pp"][0] <= 0:
        recommended = max(
            (item for item in scores if item["step"] is None),
            key=lambda item: item["accuracy"],
        )
    report = {
        "split": split,
        "n": len(ids),
        "scores": scores,
        "best": best,
        "recommended": recommended,
        "prefix": prefix,
        "max_new_tokens": max_new_tokens,
    }
    name = f"summary-prefix{prefix}" if prefix else "summary"
    temp = output_dir / f"{name}.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(output_dir / f"{name}.json")
    print(
        f"[BEST ] {best['path']} | {split}={best['accuracy']:.2%} "
        f"| tool_rate={best['tool_rate']:.2%} | n={len(ids)}"
    )
    if recommended is not best:
        print(
            f"[KEEP ] GRPO gain over {baseline_phase.upper()} is uncertain. "
            f"Retain {recommended['path']}."
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(PLANNER))
    parser.add_argument("--data", type=Path, default=Path("data/vtool"))
    parser.add_argument(
        "--interval",
        type=int,
        default=0,
        help="0 selects latest pilot save or every 100 steps for full",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_VALIDATE_LIMIT,
        help="0 evaluates the full split",
    )
    parser.add_argument("--split", choices=("chart_val", "table_val"), default="chart_val")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--prefix", type=int, default=0, help="Score the first N rows")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    validate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
