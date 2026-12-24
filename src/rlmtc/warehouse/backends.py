"""Multi-backend Vision-Language Model clients for warehouse dual-document auditing."""

from __future__ import annotations

import base64
import gc
import importlib.util
import io
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from PIL import Image

from rlmtc.config import DEFAULT_MAX_NEW_TOKENS, PLANNER, READER

BackendMode = Literal["openai", "local_hf", "mock"]
DEFAULT_PLANNER_ADAPTER = "outputs/full/full-cot-v2.1/grpo/checkpoint-50"


def _png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class VisionClient(Protocol):
    """Minimal contract shared by remote API, local GPU HF, and offline mock clients."""

    def generate(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        max_new_tokens: int = 1024,
    ) -> str: ...

    def unload(self) -> None: ...

    def describe(self) -> str: ...


class OpenAIVisionClient:
    """OpenAI-compatible Vision API client (DashScope / vLLM / SGLang / Ollama)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: int = 120,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("API Base URL 必须以 http:// 或 https:// 开头。")
        if not model.strip():
            raise ValueError("模型名称不能为空。")
        self.base_url = cleaned
        self.endpoint = (
            cleaned if cleaned.endswith("/chat/completions") else f"{cleaned}/chat/completions"
        )
        self.model = model.strip()
        self.api_key = api_key.strip()
        self.timeout = timeout

    def generate(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        max_new_tokens: int = 1024,
    ) -> str:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _png_data_url(img)}} for img in images
        ]
        content.append({"type": "text", "text": prompt})
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0,
                "max_tokens": max_new_tokens,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"远端视觉模型 API 返回 HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接远端视觉模型 API ({self.endpoint}): {exc.reason}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("远端视觉模型 API 返回为空（缺少 choices）。")
        msg_content = choices[0].get("message", {}).get("content")
        if isinstance(msg_content, str):
            return msg_content
        if isinstance(msg_content, list):
            parts = [
                str(item.get("text") or "")
                for item in msg_content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            return "\n".join(parts)
        return str(msg_content or "")

    def unload(self) -> None:
        return

    def describe(self) -> str:
        return f"openai:{self.model}@{self.base_url}"


class LocalHFVisionClient:
    """Lazy single-GPU Transformers client reusing rlmtc.eval.inference."""

    def __init__(
        self,
        *,
        model_path: str,
        adapter: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        image_tokens: int = 768,
        load_in_4bit: bool = False,
    ) -> None:
        self.model_path = model_path
        self.adapter = adapter or None
        self.max_new_tokens = max_new_tokens
        self.image_tokens = image_tokens
        self.load_in_4bit = load_in_4bit
        self._generator: Any = None

    def _ensure_loaded(self) -> Any:
        if self._generator is None:
            if self.load_in_4bit:
                if importlib.util.find_spec("bitsandbytes") is None:
                    raise RuntimeError(
                        "已启用 4-bit 量化（load_in_4bit=True），但当前环境未安装 bitsandbytes。"
                        "请安装 bitsandbytes，或改用 OpenAI 兼容 API / AutoDL 24GB+ BF16 模式。"
                    )
                raise RuntimeError(
                    "检测到 bitsandbytes，请配合 AutoDL/本地自定义量化加载器使用，或直接使用 BF16 单卡串行模式。"
                )
            from rlmtc.eval.inference import load_generator

            self._generator = load_generator(
                self.model_path,
                self.adapter,
                max_new_tokens=self.max_new_tokens,
                image_tokens=self.image_tokens,
            )
        return self._generator

    def generate(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        max_new_tokens: int = 1024,
    ) -> str:
        del max_new_tokens  # Configured at generator load time for deterministic batching.
        from rlmtc.eval.inference import build_user_message

        gen = self._ensure_loaded()
        rgb_images = [img.convert("RGB") for img in images]
        return str(gen([[build_user_message(prompt, len(rgb_images))]], [rgb_images])[0])

    def unload(self) -> None:
        if self._generator is not None:
            self._generator = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def describe(self) -> str:
        tag = f"{self.model_path}+{self.adapter}" if self.adapter else self.model_path
        return f"local_hf:{tag}"


class ScriptedMockClient:
    """Deterministic offline VisionClient for testing and zero-GPU demos."""

    def __init__(self, *, role: str, responses: dict[str, Any] | None = None) -> None:
        self.role = role
        self.responses = responses or {}
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        max_new_tokens: int = 1024,
    ) -> str:
        del max_new_tokens
        stage = self._detect_stage(prompt)
        self.calls.append({"stage": stage, "images": len(images), "prompt": prompt})

        key = stage
        if stage == "extract":
            # Alternate outbound / received when a list is provided.
            seq = self.responses.get("extract")
            if isinstance(seq, list):
                idx = sum(1 for c in self.calls if c["stage"] == "extract") - 1
                chosen = seq[min(idx, len(seq) - 1)]
                return chosen if isinstance(chosen, str) else json.dumps(chosen, ensure_ascii=False)
        val = self.responses.get(key)
        if callable(val):
            out = val(prompt, images)
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        if isinstance(val, dict):
            return json.dumps(val, ensure_ascii=False)
        if isinstance(val, str):
            return val
        if isinstance(val, list) and val:
            idx = sum(1 for c in self.calls if c["stage"] == stage) - 1
            chosen = val[min(idx, len(val) - 1)]
            return chosen if isinstance(chosen, str) else json.dumps(chosen, ensure_ascii=False)
        # Safe minimal fallback JSON
        if stage == "extract":
            return json.dumps(
                {
                    "doc_type": "outbound" if len(self.calls) == 1 else "received",
                    "transfer_order_no": "00261224-000",
                    "doc_issue": None,
                    "items": [],
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "target": "unknown",
                "status": "manual_review",
                "verdict": "manual_review",
                "reason": "mock 缺省响应，转人工复核",
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _detect_stage(prompt: str) -> str:
        if "逐行提取图片中单据的调拨单号和全部商品明细" in prompt:
            return "extract"
        if "你是仓配核单终审专家" in prompt:
            return "verify"
        if "返回高清证据图如下" in prompt:
            return "review"
        if "你是仓配异常核验的视觉工具规划助手" in prompt:
            return "plan"
        return "other"

    def unload(self) -> None:
        return

    def describe(self) -> str:
        return f"mock:{self.role}"


@dataclass(slots=True)
class BackendConfig:
    """Configuration for constructing planner (4B) and reader (8B) vision clients."""

    mode: BackendMode = "openai"
    planner_url: str = ""
    reader_url: str = ""
    planner_api_key: str = ""
    reader_api_key: str = ""
    planner_model: str = ""
    reader_model: str = ""
    base_4b: str = PLANNER
    base_8b: str = READER
    planner_adapter: str | None = DEFAULT_PLANNER_ADAPTER
    timeout: int = 120

    @classmethod
    def from_env(cls, *, mode: BackendMode = "openai") -> BackendConfig:
        shared_key = os.getenv("RLMTC_API_KEY", "")
        shared_url = os.getenv("RLMTC_API_BASE_URL", "")
        return cls(
            mode=mode,
            planner_url=os.getenv("RLMTC_PLANNER_URL", shared_url),
            reader_url=os.getenv("RLMTC_READER_URL", shared_url),
            planner_api_key=os.getenv("RLMTC_PLANNER_API_KEY", shared_key),
            reader_api_key=os.getenv("RLMTC_READER_API_KEY", shared_key),
            planner_model=os.getenv("RLMTC_PLANNER_MODEL", "qwen-vl-plus"),
            reader_model=os.getenv("RLMTC_READER_MODEL", "qwen-vl-max"),
        )


def build_dual_clients(
    config: BackendConfig,
    *,
    mock_planner_responses: dict[str, Any] | None = None,
    mock_reader_responses: dict[str, Any] | None = None,
) -> tuple[VisionClient, VisionClient]:
    """Instantiate paired (planner_client, reader_client) for the chosen backend mode."""
    if config.mode == "mock":
        return (
            ScriptedMockClient(role="4b-planner", responses=mock_planner_responses),
            ScriptedMockClient(role="8b-reader", responses=mock_reader_responses),
        )
    if config.mode == "local_hf":
        planner = LocalHFVisionClient(
            model_path=config.base_4b,
            adapter=config.planner_adapter,
        )
        reader = LocalHFVisionClient(model_path=config.base_8b)
        return planner, reader
    if config.mode == "openai":
        p_url = config.planner_url or config.reader_url
        r_url = config.reader_url or config.planner_url
        p_key = config.planner_api_key or config.reader_api_key
        r_key = config.reader_api_key or config.planner_api_key
        if not p_url or not r_url:
            raise ValueError("请填写 OpenAI 兼容 API Base URL（如 DashScope、Ollama 或自建 vLLM）。")
        planner = OpenAIVisionClient(
            base_url=p_url,
            model=config.planner_model,
            api_key=p_key,
            timeout=config.timeout,
        )
        reader = OpenAIVisionClient(
            base_url=r_url,
            model=config.reader_model,
            api_key=r_key,
            timeout=config.timeout,
        )
        return planner, reader
    raise ValueError(f"Unsupported backend mode: {config.mode!r}")
