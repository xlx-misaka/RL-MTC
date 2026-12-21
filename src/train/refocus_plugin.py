"""ms-swift 4.6.2 external plugin for SFT and GRPO."""

import base64
import io
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from swift.callbacks import callbacks_map
from swift.rewards import ORM, orms
from swift.rollout import MultiTurnScheduler, multi_turns

try:
    from src.train.monitor import TrainingMonitor
    from src.train.vtool import apply_edit, edited_prompt, parse, reward
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from monitor import TrainingMonitor
    from vtool import apply_edit, edited_prompt, parse, reward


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
            },
        }


class ReFocusReward(ORM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tool_counts = Counter()

    def pop_tool_metrics(self, accelerator):
        import torch

        keys = (
            "box",
            "highlight",
            "keep",
            "invalid",
            "direct",
            "edited_hits",
            "direct_hits",
        )
        counts = torch.tensor(
            [self.tool_counts[k] for k in keys], device=accelerator.device
        )
        data = dict(
            zip(keys, accelerator.reduce(counts, reduction="sum").tolist(), strict=True)
        )
        self.tool_counts.clear()
        edited = sum(data[k] for k in ("box", "highlight", "keep"))
        attempts = edited + data["invalid"]
        total = attempts + data["direct"]
        if not total:
            return {}
        metrics = {
            f"tool/{k}_rate": data[k] / total
            for k in ("box", "highlight", "keep", "invalid")
        }
        if attempts:
            metrics["tool/valid_rate"] = edited / attempts
        if edited:
            metrics["tool/edited_accuracy"] = data["edited_hits"] / edited
        if data["direct"]:
            metrics["tool/direct_accuracy"] = data["direct_hits"] / data["direct"]
        return metrics

    def __call__(self, completions=None, solution=None, **kwargs):
        if completions is None or solution is None:
            raise ValueError("Both completions and solution are required for scoring")
        scores = [
            reward(_extract_text(text), gt)
            for text, gt in zip(completions, solution, strict=True)
        ]

        infos = kwargs.get("rollout_infos")
        if infos is not None:
            for info, text, score in zip(infos, completions, scores, strict=True):
                action = (info or {}).get("action")
                if action in ("box", "highlight", "keep"):
                    self.tool_counts[action] += 1
                    self.tool_counts["edited_hits"] += int(score)
                elif '"tool"' in _extract_text(text):
                    self.tool_counts["invalid"] += 1
                else:
                    self.tool_counts["direct"] += 1
                    self.tool_counts["direct_hits"] += int(score)
        return scores


multi_turns["refocus_one_edit"] = ReFocusTurn
orms["refocus_match"] = ReFocusReward
callbacks_map["rlmtc_monitor"] = TrainingMonitor
