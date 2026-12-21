"""ms-swift 4.6.2 external plugin for SFT and GRPO."""

import base64
import io
import json
import re
import sys
from collections import defaultdict
from statistics import mean
from pathlib import Path

from PIL import Image
from swift.callbacks import callbacks_map
from swift.rewards import ORM, orms
from swift.rollout import MultiTurnScheduler, multi_turns

try:
    from src.train.monitor import TrainingMonitor
    from src.train.vtool import apply_edit, classify_action, edited_prompt, parse, reward
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from monitor import TrainingMonitor
    from vtool import apply_edit, classify_action, edited_prompt, parse, reward


def _prompt_key(obj):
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


def _extract_text(completion):
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        for msg in reversed(completion):
            if isinstance(msg, dict) and msg.get("role", "assistant") == "assistant":
                content = msg.get("content", "")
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
    def check_finished(self, infer_request, response_choice, current_turn):
        if current_turn >= 2 or super().check_finished(
            infer_request, response_choice, current_turn
        ):
            return True
        boxes = json.loads(infer_request.data_dict["region_map"])
        return parse(response_choice.message.content, boxes) is None

    def step(self, infer_request, response_choice, current_turn):
        boxes = json.loads(infer_request.data_dict["region_map"])
        call = parse(response_choice.message.content, boxes)
        if call is None:
            raise ValueError("Expected one valid visual tool request")
        source = infer_request.images[0]
        if isinstance(source, Image.Image):
            edited = apply_edit(source, boxes, call)
        else:
            if (
                isinstance(source, str)
                and len(source) < 1024
                and Path(source).is_file()
            ):
                raw = Path(source).read_bytes()
            elif isinstance(source, bytes):
                raw = source
            else:
                raw = base64.b64decode(source.split(",")[-1], validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                edited = apply_edit(im, boxes, call)
        image_bytes = io.BytesIO()
        edited.save(image_bytes, format="PNG")
        second = base64.b64encode(image_bytes.getvalue()).decode("ascii")
        infer_request.images = [source, second]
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


def compliant(response, action, first_turn):
    """Track the output contract separately from answer correctness."""
    if action == "invalid" or not re.fullmatch(
        r".*<answer>[^<>]+</answer>", response.strip(), re.DOTALL
    ) or response.count("<answer>") != 1 or classify_action(response) == "invalid":
        return False
    if action == "direct":
        return True
    try:
        call = json.loads(first_turn)
    except (TypeError, ValueError):
        return False
    return isinstance(call, dict) and call.get("tool") == action and set(call) == {"tool", "ids"}


class ReFocusReward(ORM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.groups = []

    def install_resampling(self, trainer):
        # Swift 4.6.2 tests the variance *before* generating each retry, so its
        # final retry is never evaluated. Here one batch is exactly one group.
        if (trainer.accelerator.num_processes != 1 or trainer.max_resample_times != 1
                or trainer.args.generation_batch_size != trainer.num_generations
                or len(trainer.reward_funcs) != 1):
            raise ValueError("Bounded resampling requires one GPU, group, reward and retry")

        def retry_once(samples, rewards_per_func):
            original = self.groups[-1]
            if len(original) != trainer.num_generations:
                raise ValueError("Incomplete prompt group in dynamic sampling")
            if len({s["reward"] for s in original}) > 1:
                return samples, rewards_per_func
            retry = trainer._rollout_samples(next(trainer.dynamic_resample_iterator))
            scores = trainer._compute_rewards_per_func(retry)
            replacement = self.groups[-1]
            if replacement is original or len(replacement) != trainer.num_generations:
                raise ValueError("Missing or incomplete retry group")
            use_retry = len({s["reward"] for s in replacement}) > 1
            for item in original if use_retry else replacement:
                item["selected"] = False
            return (retry, scores) if use_retry else (samples, rewards_per_func)

        trainer._dynamic_sampling = retry_once

    def pop_trajectories(self):
        groups, self.groups = self.groups, []
        return groups

    def pop_tool_metrics(self, accelerator):
        # The launcher enforces single-GPU generation with whole prompt groups.
        groups = self.pop_trajectories()
        selected = [g for g in groups if g[0].get("selected", True)]
        metrics = group_metrics(selected)
        if groups:
            metrics["group/generated_count"] = len(groups)
            metrics["group/retry_count"] = len(groups) - len(selected)
        return metrics

    def __call__(self, completions=None, solution=None, **kwargs):
        if completions is None or solution is None:
            raise ValueError("Both completions and solution are required for scoring")
        scores = [
            reward(_extract_text(text), gt)
            for text, gt in zip(completions, solution, strict=True)
        ]

        # Capture scored samples before Swift truncates its completion log to
        # generation_batch_size. Never retain image bytes or GPU tensors here.
        batches = defaultdict(list)
        empty = [None] * len(scores)
        record_ids = kwargs.get("record_id") or empty
        prompt_ids = kwargs.get("prompt_id") or empty
        prompts = kwargs.get("prompts") or kwargs.get("messages") or empty
        rows = zip(
            record_ids, prompt_ids, prompts,
            kwargs.get("rollout_infos") or empty, completions, solution, scores,
            strict=True,
        )
        for record_id, prompt_id, prompt_obj, info, text, gold, score in rows:
            info = info or {}
            response = _extract_text(text)
            action = classify_action(response, info)
            if record_id is not None or prompt_id is not None:
                key = (record_id, prompt_id)
            elif prompt_obj is not None:
                key = ("prompt", _prompt_key(prompt_obj), str(gold))
            else:
                key = ("solution", str(gold))
            batches[key].append({
                "record_id": record_id,
                "action": action,
                "selected": True,
                "format_ok": compliant(response, action, info.get("first_turn")),
                "ids": info.get("region_ids", []),
                "first_turn": info.get("first_turn"),
                "completion": response,
                "solution": gold,
                "reward": score,
            })
        self.groups.extend(batches.values())
        return scores


def group_metrics(groups):
    if not groups:
        return {}
    samples = [item for group in groups for item in group]
    tools = ("box", "highlight", "keep")
    edits = [x for x in samples if x["action"] in tools]
    counts = [sum(x["reward"] for x in group) for group in groups]
    mixed = sum(0 < n < len(group) for n, group in zip(counts, groups))
    metrics = {
        "group/count": len(groups),
        "tool/format_rate": mean(x["format_ok"] for x in samples),
        "group/effective_count": mixed,
        "group/effective_rate": mixed / len(groups),
        "group/all_correct_rate": mean(n == len(g) for n, g in zip(counts, groups)),
        "group/all_wrong_rate": mean(n == 0 for n in counts),
    }
    for action in (*tools, "invalid", "direct"):
        selected = [x for x in samples if x["action"] == action]
        metrics[f"tool/{action}_rate"] = len(selected) / len(samples)
        if selected and action != "invalid":
            metrics[f"tool/{action}_accuracy"] = mean(x["reward"] for x in selected)
    attempts = len(edits) + sum(x["action"] == "invalid" for x in samples)
    if attempts:
        metrics["tool/valid_rate"] = len(edits) / attempts
    if edits:
        metrics["tool/edited_accuracy"] = mean(x["reward"] for x in edits)
    gains = []
    for group in groups:
        direct = [x["reward"] for x in group if x["action"] == "direct"]
        edited = [x["reward"] for x in group if x["action"] in tools]
        if direct and edited:
            gains.append(mean(edited) - mean(direct))
    metrics["tool/paired_count"] = len(gains)
    if gains:
        metrics["tool/paired_gain"] = mean(gains)
        metrics["tool/help_rate"] = mean(g > 0 for g in gains)
        metrics["tool/harm_rate"] = mean(g < 0 for g in gains)
    return metrics


multi_turns["refocus_one_edit"] = ReFocusTurn
orms["refocus_match"] = ReFocusReward
callbacks_map["rlmtc_monitor"] = TrainingMonitor
