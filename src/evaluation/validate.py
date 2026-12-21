"""Score saved adapters on a fixed validation prefix, with no training GPU overhead."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.weights import PLANNER
from src.train.checkpoint import model_identity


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


def validate(run, model, data, interval=0, limit=64, batch_size=1):
    run, model, data = Path(run), Path(model), Path(data)
    profile = json.loads((run / "profile.json").read_text(encoding="utf-8"))
    if interval == 0:
        interval = 1 if profile.get("stage") == "pilot" else 100
    if min(interval, batch_size) < 1 or limit < 0:
        raise ValueError("Expected positive interval, batch size and nonnegative limit")
    available = sorted(checkpoints(run, interval))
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
    output = run / "validation" / f"chart_val-{limit or 'all'}"
    output.mkdir(parents=True, exist_ok=True)
    scores = []
    source = (data / "chart_val.jsonl").read_bytes()
    ids = [json.loads(line)["id"] for line in source.splitlines()[: limit or None]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Invalid chart_val IDs")
    for step, adapter in available:
        path = output / f"{step}.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.evaluation.single",
                "--split",
                "chart_val",
                "--model",
                str(model),
                "--adapter",
                str(adapter),
                "--data",
                str(data),
                "--limit",
                str(limit),
                "--batch-size",
                str(batch_size),
                "--image-tokens",
                str(profile["image_tokens"]),
                "--resume",
                "--out",
                str(path),
            ],
            check=True,
        )
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        if [r["id"] for r in rows] != ids or any(
            r["correct"] not in (0, 1) for r in rows
        ):
            raise ValueError(f"Incomplete or invalid validation: {path}")
        scores.append(
            {
                "step": step,
                "adapter": adapter.name,
                "accuracy": sum(r["correct"] for r in rows) / len(rows),
                "tool_rate": sum(bool(r.get("tool")) for r in rows) / len(rows),
            }
        )
    best = max(scores, key=lambda row: row["accuracy"])
    report = {"split": "chart_val", "n": len(ids), "scores": scores, "best": best}
    temp = output / "summary.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(output / "summary.json")
    print(
        f"[BEST ] {run / best['adapter']} | chart_val={best['accuracy']:.2%} | tool_rate={best['tool_rate']:.2%} | n={len(ids)}"
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--model", type=Path, default=Path(PLANNER))
    cli.add_argument("--data", type=Path, default=Path("data/vtool"))
    cli.add_argument("--interval", type=int, default=0, help="0 selects all pilot saves or every 100 steps for full")
    cli.add_argument("--limit", type=int, default=64)
    cli.add_argument("--batch-size", type=int, default=1)
    validate(**vars(cli.parse_args()))
