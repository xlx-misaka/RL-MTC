"""ms-swift 4.6.2 external plugin for colocated GRPO."""

import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image
from swift.callbacks import callbacks_map
from swift.rewards import ORM, orms
from swift.rollout import MultiTurnScheduler, multi_turns

try:
    from train.monitor import TrainingMonitor
    from train.vtool import apply_edit, edited_prompt, parse, reward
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
    def __call__(self, completions=None, solution=None, **kwargs):
        if completions is None or solution is None:
            raise ValueError("Both completions and solution are required for scoring")
        return [
            reward(_extract_text(text), gt)
            for text, gt in zip(completions, solution, strict=True)
        ]


multi_turns["refocus_one_edit"] = ReFocusTurn
orms["refocus_match"] = ReFocusReward
callbacks_map["rlmtc_monitor"] = TrainingMonitor
