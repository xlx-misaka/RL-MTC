"""Score saved adapters on fixed validation samples, with no training GPU overhead."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.weights import PLANNER
from src.evaluation.compare import compare
from src.evaluation.state import evaluation_rows
from src.train.checkpoint import model_identity, sft_weights
from src.train.vtool import table_holdout_hash


def accuracy(part):
    return sum(r["correct"] for r in part) / len(part) if part else None


def checkpoints(run, interval):
    for path in run.glob("checkpoint-*"):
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


def validate(run, model, data, interval=0, limit=128, batch_size=1, split="chart_val",
             prefix=0, max_new_tokens=512):
    run, model, data = Path(run), Path(model), Path(data)
    profile = json.loads((run / "profile.json").read_text(encoding="utf-8"))
    latest_only = interval == 0 and profile.get("stage") == "pilot"
    if interval == 0:
        interval = 1 if latest_only else 100
    if min(interval, batch_size) < 1 or limit < 0:
        raise ValueError("Expected positive interval, batch size and nonnegative limit")
    if prefix < 0 or max_new_tokens < 1:
        raise ValueError("Invalid prefix or generation budget")
    available = sorted(checkpoints(run, interval))
    if latest_only:
        available = available[-1:]
    if not available:
        raise ValueError(
            "No eligible saved adapters. Pass the run directory and check --interval."
        )
    if "base_model" in profile:
        saved_base = profile["base_model"]
        actual_base = model_identity(model)
        if isinstance(saved_base, dict) and "sha256" in saved_base:
            if actual_base["sha256"] != saved_base["sha256"]:
                raise ValueError("Base model differs from training")
        elif actual_base != saved_base:
            raise ValueError("Base model differs from training")
    if split not in ("chart_val", "table_val"):
        raise ValueError("Only validation splits are allowed for selection")
    if split == "table_val":
        if not profile.get("table_val_sha256") or profile["table_val_sha256"] != table_holdout_hash(data):
            raise ValueError("Cannot verify table holdout for this training run")
    records, _ = evaluation_rows(data, split, limit)
    if prefix > len(records) or (0 < prefix < len(records) and prefix % batch_size):
        raise ValueError("--prefix must fit the selection and end on a batch boundary")
    ids = [r["id"] for r in records[:prefix or None]]
    suffix = "" if max_new_tokens == 512 else f"-tokens{max_new_tokens}"
    output = run / "validation" / f"{split}-{limit or 'all'}{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    candidates = []
    if profile.get("phase") == "grpo":
        sft = Path(profile["sft_checkpoint"])
        local = run.parent / "sft" / sft.name
        if not sft.exists():
            sft = local
        if not (sft / "adapter_model.safetensors").is_file():
            raise ValueError(f"Missing SFT baseline: {sft}")
        if profile.get("sft_identity") and sft_weights(sft) != profile["sft_identity"]:
            raise ValueError("SFT baseline differs from GRPO parent")
        candidates.extend([("base", None, None), ("sft", None, sft)])
    candidates.extend((profile.get("phase", "grpo"), step, path) for step, path in available)
    scores = []
    baseline = None
    print(f"[PLAN ] {len(candidates)} models x {len(ids)} questions before cache reuse", flush=True)
    for index, (phase, step, adapter) in enumerate(candidates, 1):
        print(f"[MODEL] {index}/{len(candidates)} {phase} {step or ''}", flush=True)
        path = output / f"{step if step is not None else phase}.jsonl"
        subprocess.run([
            sys.executable, "-m", "src.evaluation.single",
            "--split", split, "--model", str(model),
            *(["--adapter", str(adapter)] if adapter else []),
            "--data", str(data), "--limit", str(limit),
            "--batch-size", str(batch_size), "--image-tokens", str(profile["image_tokens"]),
            "--max-new-tokens", str(max_new_tokens), "--stop-after", str(prefix),
            "--resume", "--out", str(path),
        ], check=True)
        rows = list(map(json.loads, path.read_bytes().splitlines()[:prefix or None]))
        if [r["id"] for r in rows] != ids or any(r["correct"] not in (0, 1) for r in rows):
            raise ValueError(f"Incomplete or invalid validation: {path}")
        edited = [r for r in rows if r.get("tool")]
        score = {
            "phase": phase, "step": step, "adapter": adapter.name if adapter else None,
            "path": str(adapter or model), "accuracy": accuracy(rows),
            "tool_rate": len(edited) / len(rows), "edited_accuracy": accuracy(edited),
            "by_source": {
                key: accuracy([r for r in rows if r.get("source") == key])
                for key in sorted({r["source"] for r in rows if "source" in r})
            },
        }
        if phase == "sft" and step is None:
            baseline = rows
        if baseline is not None and phase == "grpo":
            score["vs_sft"] = compare(output / "sft.jsonl", path, limit=prefix or None)
            pairs = [(a["correct"], b["correct"]) for a, b in zip(baseline, rows, strict=True)]
            score["vs_sft"].update(gained=pairs.count((0, 1)), lost=pairs.count((1, 0)))
        scores.append(score)
    best = max(scores, key=lambda row: row["accuracy"])
    # Keep the raw winner visible even when a small gain is uncertain.
    recommended = best
    if "vs_sft" in best and best["vs_sft"]["ci95_pp"][0] <= 0:
        recommended = max((s for s in scores if s["step"] is None), key=lambda s: s["accuracy"])
    report = {
        "split": split, "n": len(ids), "scores": scores, "best": best,
        "recommended": recommended,
    }
    report.update(prefix=prefix, max_new_tokens=max_new_tokens)
    name = f"summary-prefix{prefix}" if prefix else "summary"
    temp = output / f"{name}.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(output / f"{name}.json")
    print(
        f"[BEST ] {best['path']} | {split}={best['accuracy']:.2%} | tool_rate={best['tool_rate']:.2%} | n={len(ids)}"
    )
    if recommended is not best:
        print(f"[KEEP ] GRPO gain over SFT is uncertain. Retain {recommended['path']}.")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--model", type=Path, default=Path(PLANNER))
    cli.add_argument("--data", type=Path, default=Path("data/vtool"))
    cli.add_argument("--interval", type=int, default=0, help="0 selects latest pilot save or every 100 steps for full")
    cli.add_argument("--limit", type=int, default=128)
    cli.add_argument("--split", choices=("chart_val", "table_val"), default="chart_val")
    cli.add_argument("--batch-size", type=int, default=1)
    cli.add_argument("--prefix", type=int, default=0, help="Score the first N rows of the same selection")
    cli.add_argument("--max-new-tokens", type=int, default=512)
    validate(**vars(cli.parse_args()))
