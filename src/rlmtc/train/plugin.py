"""ms-swift 4.6.2 external plugin registering tool rollout, reward, and monitor."""

from __future__ import annotations

import base64
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image
from swift.callbacks import callbacks_map
from swift.rewards import ORM, orms
from swift.rollout import MultiTurnScheduler, multi_turns

from rlmtc.tools.visual import apply_edit, classify_action, edited_prompt, parse, reward
from rlmtc.train.monitor import TrainingMonitor


def _prompt_key(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list) and obj:
        first = obj[0]
        return (
            json.dumps(first, sort_keys=True, ensure_ascii=False, default=str)
            if isinstance(first, dict)
            else str(first)
        )
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        for message in reversed(completion):
            if isinstance(message, dict) and message.get("role", "assistant") == "assistant":
                content = message.get("content", "")
                break
        else:
            last = completion[-1]
            content = last.get("content", "") if isinstance(last, dict) else str(last)
        if isinstance(content, list):
            return "\n".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and "text" in item
            )
        return str(content)
    return "" if completion is None else str(completion)


class ReFocusTurn(MultiTurnScheduler):
    """Single optional visual edit followed by a final answer turn."""

    def check_finished(
        self,
        infer_request: Any,
        response_choice: Any,
        current_turn: int,
    ) -> bool:
        if current_turn >= 2 or super().check_finished(
            infer_request, response_choice, current_turn
        ):
            return True
        boxes = json.loads(infer_request.data_dict["region_map"])
        return parse(response_choice.message.content, boxes) is None

    def step(
        self,
        infer_request: Any,
        response_choice: Any,
        current_turn: int,
    ) -> dict[str, Any]:
        boxes = json.loads(infer_request.data_dict["region_map"])
        call = parse(response_choice.message.content, boxes)
        if call is None:
            raise ValueError("Expected one valid visual tool request")
        source = infer_request.images[0]
        if isinstance(source, Image.Image):
            edited = apply_edit(source, boxes, call)
        else:
            if isinstance(source, str) and len(source) < 1024 and Path(source).is_file():
                raw = Path(source).read_bytes()
            elif isinstance(source, bytes):
                raw = source
            else:
                raw = base64.b64decode(source.split(",")[-1], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                edited = apply_edit(image, boxes, call)
        buffer = io.BytesIO()
        edited.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        infer_request.images = [source, encoded]
        infer_request.messages.append(
            {"role": "user", "content": "<image>" + edited_prompt(call, boxes)}
        )
        return {
            "infer_request": infer_request,
            "rollout_infos": {
                "images": list(infer_request.images),
                "action": call["tool"],
                "region_ids": call["ids"],
                "first_turn": response_choice.message.content,
            },
        }


def is_compliant(response: str, action: str, first_turn: str | None) -> bool:
    """Track output contract compliance separately from answer correctness."""
    if (
        action == "invalid"
        or not re.fullmatch(r".*<answer>[^<>]+</answer>", response.strip(), re.DOTALL)
        or response.count("<answer>") != 1
        or classify_action(response) == "invalid"
    ):
        return False
    if action == "direct":
        return True
    try:
        call = json.loads(first_turn) if first_turn is not None else None
    except (TypeError, ValueError):
        return False
    return (
        isinstance(call, dict)
        and call.get("tool") == action
        and set(call) == {"tool", "ids"}
    )


class ReFocusReward(ORM):
    """Exact-match answer reward with per-group trajectory telemetry."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.groups: list[list[dict[str, Any]]] = []

    def install_resampling(self, trainer: Any) -> None:
        if (
            trainer.accelerator.num_processes != 1
            or trainer.max_resample_times != 1
            or trainer.args.generation_batch_size != trainer.num_generations
            or len(trainer.reward_funcs) != 1
        ):
            raise ValueError("Bounded resampling requires one GPU, group, reward, and retry")

        def retry_once(samples: Any, rewards_per_func: Any):
            original = self.groups[-1]
            if len(original) != trainer.num_generations:
                raise ValueError("Incomplete prompt group in dynamic sampling")
            if len({item["reward"] for item in original}) > 1:
                return samples, rewards_per_func
            retry = trainer._rollout_samples(next(trainer.dynamic_resample_iterator))
            scores = trainer._compute_rewards_per_func(retry)
            replacement = self.groups[-1]
            if replacement is original or len(replacement) != trainer.num_generations:
                raise ValueError("Missing or incomplete retry group")
            use_retry = len({item["reward"] for item in replacement}) > 1
            for item in original if use_retry else replacement:
                item["selected"] = False
            return (retry, scores) if use_retry else (samples, rewards_per_func)

        trainer._dynamic_sampling = retry_once

    def pop_trajectories(self) -> list[list[dict[str, Any]]]:
        groups, self.groups = self.groups, []
        return groups

    def pop_tool_metrics(self, accelerator: Any) -> dict[str, int | float]:
        groups = self.pop_trajectories()
        selected = [group for group in groups if group[0].get("selected", True)]
        metrics = group_metrics(selected)
        if groups:
            metrics["group/generated_count"] = len(groups)
            metrics["group/retry_count"] = len(groups) - len(selected)
        return metrics

    def __call__(
        self,
        completions: list[Any] | None = None,
        solution: list[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        if completions is None or solution is None:
            raise ValueError("Both completions and solution are required for scoring")
        scores = [
            reward(_extract_text(text), gold)
            for text, gold in zip(completions, solution, strict=True)
        ]

        batches: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        empty = [None] * len(scores)
        record_ids = kwargs.get("record_id") or empty
        prompt_ids = kwargs.get("prompt_id") or empty
        prompts = kwargs.get("prompts") or kwargs.get("messages") or empty
        rows = zip(
            record_ids,
            prompt_ids,
            prompts,
            kwargs.get("rollout_infos") or empty,
            completions,
            solution,
            scores,
            strict=True,
        )
        for record_id, prompt_id, prompt_obj, info, text, gold, score in rows:
            info = info or {}
            response = _extract_text(text)
            action = classify_action(response, info)
            if record_id is not None or prompt_id is not None:
                key: tuple[Any, ...] = (record_id, prompt_id)
            elif prompt_obj is not None:
                key = ("prompt", _prompt_key(prompt_obj), str(gold))
            else:
                key = ("solution", str(gold))
            batches[key].append(
                {
                    "record_id": record_id,
                    "action": action,
                    "selected": True,
                    "format_ok": is_compliant(response, action, info.get("first_turn")),
                    "ids": info.get("region_ids", []),
                    "first_turn": info.get("first_turn"),
                    "completion": response,
                    "solution": gold,
                    "reward": score,
                }
            )
        self.groups.extend(batches.values())
        return scores


def group_metrics(groups: list[list[dict[str, Any]]]) -> dict[str, int | float]:
    if not groups:
        return {}
    samples = [item for group in groups for item in group]
    tools = ("box", "highlight", "keep")
    edits = [item for item in samples if item["action"] in tools]
    counts = [sum(item["reward"] for item in group) for group in groups]
    mixed = sum(0 < count < len(group) for count, group in zip(counts, groups, strict=True))
    metrics: dict[str, int | float] = {
        "group/count": len(groups),
        "tool/format_rate": mean(item["format_ok"] for item in samples),
        "group/effective_count": mixed,
        "group/effective_rate": mixed / len(groups),
        "group/all_correct_rate": mean(count == len(group) for count, group in zip(counts, groups, strict=True)),
        "group/all_wrong_rate": mean(count == 0 for count in counts),
    }
    for action in (*tools, "invalid", "direct"):
        selected = [item for item in samples if item["action"] == action]
        metrics[f"tool/{action}_rate"] = len(selected) / len(samples)
        if selected and action != "invalid":
            metrics[f"tool/{action}_accuracy"] = mean(item["reward"] for item in selected)
    attempts = len(edits) + sum(item["action"] == "invalid" for item in samples)
    if attempts:
        metrics["tool/valid_rate"] = len(edits) / attempts
    if edits:
        metrics["tool/edited_accuracy"] = mean(item["reward"] for item in edits)
    gains = []
    for group in groups:
        direct = [item["reward"] for item in group if item["action"] == "direct"]
        edited = [item["reward"] for item in group if item["action"] in tools]
        if direct and edited:
            gains.append(mean(edited) - mean(direct))
    metrics["tool/paired_count"] = len(gains)
    if gains:
        metrics["tool/paired_gain"] = mean(gains)
        metrics["tool/help_rate"] = mean(gain > 0 for gain in gains)
        metrics["tool/harm_rate"] = mean(gain < 0 for gain in gains)
    return metrics


multi_turns["refocus_one_edit"] = ReFocusTurn
orms["refocus_match"] = ReFocusReward
callbacks_map["rlmtc_monitor"] = TrainingMonitor
