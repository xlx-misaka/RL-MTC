"""Generate rejection-sampled concise CoT targets for SFT demonstrations via vLLM."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, cast

from PIL import Image

from rlmtc.config import PLANNER
from rlmtc.data.demos import format_answer
from rlmtc.eval.inference import build_user_message
from rlmtc.tools.visual import classify_action, extract_answer, normalized, reward
from rlmtc.train.planner import vllm_plugins

DIRECT_COT_INSTRUCTION = (
    "Reason briefly in 1 to 3 concise sentences showing the key values read from "
    "the image and any arithmetic step, then give ONLY the final short answer "
    "inside <answer>...</answer> (do not add % or extra units unless required)."
)
EDIT_COT_INSTRUCTION = (
    "Reason briefly in 1 to 3 concise sentences showing the key values and any "
    "arithmetic step, then give ONLY the final short answer inside "
    "<answer>...</answer> (do not add % or extra units unless required)."
)

_ANSWER_TAG_RE = re.compile(r"<answer>\s*([^<>]+?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_TRAILING_DOT_RE = re.compile(r"</answer>\s*\.+\s*$", re.IGNORECASE)


def build_cot_messages(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Build chat messages prompting concise 1-3 sentence CoT without changing stored prompts."""
    messages = row["messages"]
    if len(messages) == 2:
        raw_prompt = messages[0]["content"].removeprefix("<image>").strip()
        if "\nQuestion: " in raw_prompt:
            question = raw_prompt.split("\nQuestion: ", 1)[1].strip()
        else:
            question = raw_prompt
        return [build_user_message(f"{DIRECT_COT_INSTRUCTION}\nQuestion: {question}", 1)]
    if len(messages) == 4:
        turn1_user = messages[0]["content"].removeprefix("<image>").strip()
        turn1_assistant = messages[1]["content"]
        turn2_user = messages[2]["content"].removeprefix("<image>").strip()
        return [
            build_user_message(turn1_user, 1),
            {"role": "assistant", "content": turn1_assistant},
            build_user_message(f"{turn2_user} {EDIT_COT_INSTRUCTION}", 1),
        ]
    raise ValueError(f"Unexpected SFT message length: {len(messages)}")


def validate_cot_candidate(
    text: str | None,
    gold: Any,
    *,
    min_chars: int = 15,
    max_chars: int = 500,
) -> str | None:
    """Validate a candidate reply and normalize %-only exact numeric mismatches."""
    if not text:
        return None
    cleaned = _TRAILING_DOT_RE.sub("</answer>", text.strip())
    if not cleaned:
        return None
    # Reject tool JSON leakage or malformed/duplicate <answer> tags.
    if '{"tool"' in cleaned or classify_action(cleaned) == "invalid":
        return None
    lower = cleaned.lower()
    if lower.count("<answer>") != 1 or lower.count("</answer>") != 1:
        return None
    if not lower.endswith("</answer>"):
        return None
    match = _ANSWER_TAG_RE.search(cleaned)
    if match is None or match.end() != len(cleaned):
        return None

    prefix = cleaned[: match.start()].strip()
    if not (min_chars <= len(prefix) <= max_chars):
        return None
    if "<" in prefix or ">" in prefix:
        return None

    answer_text = match.group(1).strip()
    if not answer_text:
        return None

    candidate = f"{prefix}\n<answer>{answer_text}</answer>"
    gold_str = str(gold).strip()
    if reward(candidate, gold_str) == 1.0:
        return candidate if _is_strict_compliant(candidate) else None

    # Allow normalizing a lone trailing '%' when the underlying number matches exactly.
    pred = extract_answer(candidate)
    if (
        pred.endswith("%")
        and not gold_str.endswith("%")
        and normalized(pred.rstrip("%").strip()) == normalized(gold_str)
    ):
        fixed_answer = format_answer(gold_str)
        fixed = f"{prefix}\n<answer>{fixed_answer}</answer>"
        if reward(fixed, gold_str) == 1.0 and _is_strict_compliant(fixed):
            return fixed
    return None


def _is_strict_compliant(candidate: str) -> bool:
    return (
        candidate.count("<answer>") == 1
        and re.fullmatch(r".*<answer>[^<>]+</answer>", candidate.strip(), re.DOTALL) is not None
        and classify_action(candidate) != "invalid"
    )


def select_best_cot(
    candidates: list[str],
    gold: Any,
    *,
    target_chars: int = 120,
) -> str | None:
    """Pick the valid CoT candidate whose reasoning prefix length is closest to target_chars."""
    valid: list[tuple[int, str]] = []
    for raw in candidates:
        normalized_reply = validate_cot_candidate(raw, gold)
        if normalized_reply is not None:
            prefix_len = len(normalized_reply.rsplit("\n<answer>", 1)[0].strip())
            valid.append((abs(prefix_len - target_chars), normalized_reply))
    if not valid:
        return None
    valid.sort(key=lambda item: (item[0], len(item[1])))
    return valid[0][1]


def _load_rgb_capped(path: Path, max_pixels: int) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    pixels = width * height
    if pixels > max_pixels:
        scale = math.sqrt(max_pixels / pixels)
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    return image


def _make_vllm_runner(
    model_dir: Path,
    image_tokens: int,
    batch_size: int,
):
    os.environ.setdefault("VLLM_PLUGINS", vllm_plugins())
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    max_pixels = image_tokens * 32 * 32
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 2, "video": 0},
        trust_remote_code=True,
    )

    def run_batch(
        rows: list[dict[str, Any]],
        data_dir: Path,
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[list[str]]:
        params = SamplingParams(
            n=n,
            temperature=temperature,
            top_p=top_p if temperature > 0 else 1.0,
            max_tokens=max_tokens,
        )
        results: list[list[str]] = []
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            requests: list[dict[str, Any]] = []
            for row in chunk:
                chat_msgs = build_cot_messages(row)
                prompt_text = processor.apply_chat_template(
                    chat_msgs, tokenize=False, add_generation_prompt=True
                )
                pil_images = [
                    _load_rgb_capped(data_dir / rel_path, max_pixels)
                    for rel_path in row["images"]
                ]
                requests.append(
                    {
                        "prompt": prompt_text,
                        "multi_modal_data": {"image": pil_images},
                    }
                )
            outputs = llm.generate(cast(Any, requests), params)
            for out in outputs:
                results.append([cand.text for cand in out.outputs])
            for req in requests:
                for img in req["multi_modal_data"]["image"]:
                    img.close()
            print(
                f"[COT  ] generated {min(start + batch_size, len(rows))}/{len(rows)} "
                f"(n={n}, temp={temperature})",
                flush=True,
            )
        return results

    return run_batch


def generate_cot_sft(
    data_dir: Path,
    model_dir: Path,
    *,
    image_tokens: int = 768,
    batch_size: int = 128,
    n_resample: int = 6,
    temperature: float = 0.7,
    max_tokens: int = 256,
    runner: Any = None,
) -> dict[str, Any]:
    """Upgrade data_dir/sft.jsonl with verified CoT responses, backing up sft_short.jsonl."""
    started = time.perf_counter()
    sft_path = data_dir / "sft.jsonl"
    backup_path = data_dir / "sft_short.jsonl"
    if not backup_path.exists():
        shutil.copy2(sft_path, backup_path)
    source_rows = [
        json.loads(line) for line in backup_path.read_text(encoding="utf-8").splitlines()
    ]
    manifest_rows = [
        json.loads(line)
        for line in (data_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    solutions = {
        rec["record_id"]: rec["solution"]
        for rec in map(json.loads, (data_dir / "grpo.jsonl").read_text(encoding="utf-8").splitlines())
    }
    if len(source_rows) != len(manifest_rows):
        raise ValueError("sft.jsonl and manifest.jsonl length mismatch")

    golds = [solutions[meta["id"]] for meta in manifest_rows]
    run_batch = runner or _make_vllm_runner(model_dir, image_tokens, batch_size)

    # Pass 1: greedy CoT generation across all rows.
    pass1_outputs = run_batch(
        source_rows,
        data_dir,
        n=1,
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
    )
    selected: list[str | None] = [None] * len(source_rows)
    origin: list[str] = ["fallback"] * len(source_rows)
    miss_indices: list[int] = []
    for idx, (cands, gold) in enumerate(zip(pass1_outputs, golds, strict=True)):
        chosen = select_best_cot(cands, gold)
        if chosen is not None:
            selected[idx] = chosen
            origin[idx] = "pass1"
        else:
            miss_indices.append(idx)

    print(
        f"[COT  ] pass1 hits={len(source_rows) - len(miss_indices)}/{len(source_rows)} "
        f"| pending_pass2={len(miss_indices)}",
        flush=True,
    )

    # Pass 2: temperature resampling on rows that missed Pass 1.
    if miss_indices and n_resample > 0:
        miss_rows = [source_rows[idx] for idx in miss_indices]
        pass2_outputs = run_batch(
            miss_rows,
            data_dir,
            n=n_resample,
            temperature=temperature,
            top_p=0.9,
            max_tokens=max_tokens,
        )
        rescued = 0
        for idx, cands in zip(miss_indices, pass2_outputs, strict=True):
            chosen = select_best_cot(cands, golds[idx])
            if chosen is not None:
                selected[idx] = chosen
                origin[idx] = "pass2"
                rescued += 1
        print(f"[COT  ] pass2 rescued={rescued}/{len(miss_indices)}", flush=True)

    # Assemble updated rows preserving original prompts, Turn-1 tool calls, and images.
    updated_rows: list[dict[str, Any]] = []
    prefix_lengths: list[int] = []
    by_origin: Counter[str] = Counter()
    by_bucket: dict[str, Counter[str]] = {}
    samples: list[dict[str, Any]] = []
    for row, meta, gold, reply, src in zip(
        source_rows, manifest_rows, golds, selected, origin, strict=True
    ):
        kind = meta["id"].split("_", 1)[0]
        bucket = f"{kind}:{meta['action']}"
        by_bucket.setdefault(bucket, Counter())
        by_origin[src] += 1
        if reply is not None:
            final_content = reply
            prefix_lengths.append(len(reply.rsplit("\n<answer>", 1)[0].strip()))
            by_bucket[bucket]["cot"] += 1
            if len(samples) < 6 and (
                len(samples) < 3 or (kind == "table" and not any(s["kind"] == "table" for s in samples))
            ):
                samples.append(
                    {
                        "id": meta["id"],
                        "kind": kind,
                        "action": meta["action"],
                        "origin": src,
                        "gold": gold,
                        "response": final_content,
                    }
                )
        else:
            final_content = f"<answer>{format_answer(str(gold).strip())}</answer>"
            by_bucket[bucket]["fallback"] += 1
        if reward(final_content, gold) != 1.0:
            raise ValueError(f"Generated reply failed exact-match check: {meta['id']}")
        new_messages = [*row["messages"][:-1], {"role": "assistant", "content": final_content}]
        updated_rows.append({**row, "messages": new_messages})

    cot_count = by_origin["pass1"] + by_origin["pass2"]
    report: dict[str, Any] = {
        "total": len(updated_rows),
        "cot_count": cot_count,
        "cot_rate": cot_count / len(updated_rows) if updated_rows else 0.0,
        "pass1": by_origin["pass1"],
        "pass2": by_origin["pass2"],
        "fallback": by_origin["fallback"],
        "avg_prefix_chars": (
            round(sum(prefix_lengths) / len(prefix_lengths), 1) if prefix_lengths else 0.0
        ),
        "by_bucket": {k: dict(v) for k, v in sorted(by_bucket.items())},
        "samples": samples,
        "seconds": round(time.perf_counter() - started, 1),
    }

    tmp_sft = sft_path.with_suffix(".jsonl.tmp")
    tmp_sft.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in updated_rows) + "\n",
        encoding="utf-8",
    )
    tmp_sft.replace(sft_path)

    report_path = data_dir / "sft_cot_report.json"
    tmp_report = report_path.with_suffix(".json.tmp")
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_report.replace(report_path)
    print(
        f"[DONE ] CoT-SFT {cot_count}/{len(updated_rows)} ({report['cot_rate']:.1%}) "
        f"| pass1={report['pass1']} pass2={report['pass2']} fallback={report['fallback']} "
        f"| avg_prefix={report['avg_prefix_chars']} chars | {report['seconds']}s",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/vtool"))
    parser.add_argument("--model", type=Path, default=Path(PLANNER))
    parser.add_argument("--image-tokens", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-resample", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    generate_cot_sft(
        args.data,
        args.model,
        image_tokens=args.image_tokens,
        batch_size=args.batch_size,
        n_resample=args.n_resample,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
