"""Disk-persisted warehouse document library for built-in and custom transfer orders."""

from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_LIBRARY_DIR = Path("data/warehouse")
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_doc_id(doc_id: str) -> str:
    cleaned = doc_id.strip()
    if not cleaned or not _DOC_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"非法的单据 ID：{doc_id!r}")
    return cleaned


def _validate_side(side: str) -> str:
    if side not in ("outbound", "received"):
        raise ValueError(f"非法的单据面：{side!r}（仅支持 outbound / received）")
    return side


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.width, img.height


class WarehouseDocumentLibrary:
    """Thread-safe, path-traversal-safe disk storage for warehouse transfer orders.

    Layout:
      <root>/builtin/<01..07>/{outbound.png, received.png, regions.json, meta.json}
      <root>/custom/<doc_id>/{outbound.png, received.png, meta.json[, regions.json]}
    """

    def __init__(self, root: Path = DEFAULT_LIBRARY_DIR) -> None:
        self.root = Path(root)
        self.builtin_dir = self.root / "builtin"
        self.custom_dir = self.root / "custom"
        self._lock = threading.RLock()
        self.builtin_dir.mkdir(parents=True, exist_ok=True)
        self.custom_dir.mkdir(parents=True, exist_ok=True)

    def _safe_dir(self, base: Path, doc_id: str) -> Path:
        safe_id = _validate_doc_id(doc_id)
        base_resolved = base.resolve()
        target = (base_resolved / safe_id).resolve()
        if target.parent != base_resolved:
            raise ValueError(f"非法的单据路径：{doc_id!r}")
        return target

    # ---------------- Built-in orders ----------------

    def materialize_builtin(
        self,
        case_id: str,
        meta: dict[str, Any],
        candidates: dict[str, dict[str, Any]],
        outbound_img: Image.Image,
        received_img: Image.Image,
        *,
        force: bool = False,
    ) -> Path:
        """Ensure built-in order assets exist on disk without clobbering user-replaced PNGs."""
        with self._lock:
            target = self._safe_dir(self.builtin_dir, case_id)
            target.mkdir(parents=True, exist_ok=True)
            out_path = target / "outbound.png"
            rec_path = target / "received.png"
            if force or not out_path.is_file():
                outbound_img.convert("RGB").save(out_path, format="PNG")
            if force or not rec_path.is_file():
                received_img.convert("RGB").save(rec_path, format="PNG")
            (target / "regions.json").write_text(
                json.dumps(candidates, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (target / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return target

    def load_builtin_images(self, case_id: str) -> tuple[Image.Image, Image.Image] | None:
        """Load built-in outbound/received PNGs from disk if both exist."""
        with self._lock:
            target = self._safe_dir(self.builtin_dir, case_id)
            out_path = target / "outbound.png"
            rec_path = target / "received.png"
            if not (out_path.is_file() and rec_path.is_file()):
                return None
            with Image.open(out_path) as oi, Image.open(rec_path) as ri:
                return oi.convert("RGB"), ri.convert("RGB")

    # ---------------- Custom orders CRUD ----------------

    def _custom_summary(self, doc_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(meta.get("id") or doc_dir.name)
        order_no = str(meta.get("order_no") or doc_id)
        warehouse_from = str(meta.get("warehouse_from") or "华东智慧总仓")
        warehouse_to = str(meta.get("warehouse_to") or "待指定分仓")
        doc_date = str(meta.get("doc_date") or "")
        has_regions = (doc_dir / "regions.json").is_file()
        out_path = doc_dir / "outbound.png"
        rec_path = doc_dir / "received.png"
        ow, oh = _image_size(out_path) if out_path.is_file() else (1200, 840)
        rw, rh = _image_size(rec_path) if rec_path.is_file() else (1200, 840)
        return {
            "id": doc_id,
            "source": "custom",
            "label": f"{order_no} · {warehouse_to}",
            "summary": f"{warehouse_from} → {warehouse_to} · {doc_date} · 自定义上传单据".strip(" ·"),
            "order_no_out": order_no,
            "order_no_rec": order_no,
            "warehouse_from": warehouse_from,
            "warehouse_to": warehouse_to,
            "doc_date": doc_date,
            "order_conflict": False,
            "has_regions": has_regions,
            "created_at": str(meta.get("created_at") or ""),
            "updated_at": str(meta.get("updated_at") or ""),
            "outbound_size": [ow, oh],
            "received_size": [rw, rh],
            "outbound_url": f"/api/warehouse/image/{doc_id}/outbound",
            "received_url": f"/api/warehouse/image/{doc_id}/received",
            "counts": {"total": 0, "consistent": 0, "diff": 0, "manual_review": 0},
        }

    def has_custom(self, doc_id: str) -> bool:
        try:
            target = self._safe_dir(self.custom_dir, doc_id)
        except ValueError:
            return False
        return target.is_dir() and (target / "meta.json").is_file()

    def list_custom(self) -> list[dict[str, Any]]:
        """Return all persisted custom orders sorted newest-first by created_at."""
        with self._lock:
            items: list[dict[str, Any]] = []
            if not self.custom_dir.is_dir():
                return items
            for child in self.custom_dir.iterdir():
                meta_path = child / "meta.json"
                if not child.is_dir() or not meta_path.is_file():
                    continue
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(meta, dict):
                    continue
                items.append(self._custom_summary(child, meta))
            items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
            return items

    def get_custom(self, doc_id: str) -> dict[str, Any]:
        """Return detailed metadata, image geometry, and optional regions for one custom order."""
        with self._lock:
            target = self._safe_dir(self.custom_dir, doc_id)
            meta_path = target / "meta.json"
            if not meta_path.is_file():
                raise KeyError(f"未找到自定义单据：{doc_id!r}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            summary = self._custom_summary(target, meta)
            candidates: dict[str, Any] | None = None
            reg_path = target / "regions.json"
            if reg_path.is_file():
                parsed = json.loads(reg_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    candidates = parsed
            ow, oh = summary["outbound_size"]
            rw, rh = summary["received_size"]
            return {
                **summary,
                "geometry": {
                    "width": ow,
                    "height": oh,
                    "outbound_width": ow,
                    "outbound_height": oh,
                    "received_width": rw,
                    "received_height": rh,
                    "order_outbound": None,
                    "order_received": None,
                    "all_outbound_rows": [],
                    "all_received_rows": [],
                },
                "default_target": "",
                "default_query": "",
                "timings": {},
                "items": [],
                "candidates": candidates,
                "outbound_doc": None,
                "received_doc": None,
                "extract_prompt": "",
            }

    def load_custom_image_bytes(self, doc_id: str, side: str) -> bytes:
        """Read raw PNG bytes for a custom order side."""
        clean_side = _validate_side(side)
        with self._lock:
            target = self._safe_dir(self.custom_dir, doc_id)
            img_path = target / f"{clean_side}.png"
            if not img_path.is_file():
                raise KeyError(f"未找到自定义单据图片：{doc_id}/{clean_side}")
            return img_path.read_bytes()

    def load_custom_images(
        self, doc_id: str
    ) -> tuple[Image.Image, Image.Image, dict[str, dict[str, Any]] | None, dict[str, Any]]:
        """Load PIL images, optional regions dict, and metadata for pipeline execution."""
        with self._lock:
            target = self._safe_dir(self.custom_dir, doc_id)
            out_path = target / "outbound.png"
            rec_path = target / "received.png"
            meta_path = target / "meta.json"
            if not (out_path.is_file() and rec_path.is_file() and meta_path.is_file()):
                raise KeyError(f"未找到自定义单据：{doc_id!r}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            candidates: dict[str, dict[str, Any]] | None = None
            reg_path = target / "regions.json"
            if reg_path.is_file():
                parsed = json.loads(reg_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    candidates = parsed
            with Image.open(out_path) as oi, Image.open(rec_path) as ri:
                return oi.convert("RGB"), ri.convert("RGB"), candidates, meta

    def create_custom(
        self,
        order_no: str,
        warehouse_to: str,
        outbound_img: Image.Image,
        received_img: Image.Image,
        *,
        warehouse_from: str = "华东智慧总仓",
        doc_date: str | None = None,
        regions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a new custom transfer order pair to disk and return its summary."""
        now = datetime.now()
        stamp = now.strftime("%Y%m%d-%H%M%S")
        doc_id = f"ord-{stamp}-{uuid.uuid4().hex[:4]}"
        clean_order = order_no.strip() or f"TR-CUSTOM-{stamp[-6:]}"
        clean_to = warehouse_to.strip() or "自定义分仓"
        clean_from = warehouse_from.strip() or "华东智慧总仓"
        clean_date = (doc_date or now.strftime("%Y-%m-%d")).strip()
        iso_now = now.isoformat(timespec="seconds")

        with self._lock:
            target = self._safe_dir(self.custom_dir, doc_id)
            target.mkdir(parents=True, exist_ok=True)
            outbound_img.convert("RGB").save(target / "outbound.png", format="PNG")
            received_img.convert("RGB").save(target / "received.png", format="PNG")
            if regions is not None:
                (target / "regions.json").write_text(
                    json.dumps(regions, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            meta = {
                "id": doc_id,
                "order_no": clean_order,
                "warehouse_from": clean_from,
                "warehouse_to": clean_to,
                "doc_date": clean_date,
                "created_at": iso_now,
                "updated_at": iso_now,
            }
            (target / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return self._custom_summary(target, meta)

    def update_custom(
        self,
        doc_id: str,
        *,
        order_no: str | None = None,
        warehouse_to: str | None = None,
        warehouse_from: str | None = None,
        doc_date: str | None = None,
        outbound_img: Image.Image | None = None,
        received_img: Image.Image | None = None,
        regions: dict[str, Any] | None = None,
        clear_regions: bool = False,
    ) -> dict[str, Any]:
        """Update metadata, images, or optional regions for an existing custom order."""
        with self._lock:
            target = self._safe_dir(self.custom_dir, doc_id)
            meta_path = target / "meta.json"
            if not meta_path.is_file():
                raise KeyError(f"未找到自定义单据：{doc_id!r}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if order_no is not None and order_no.strip():
                meta["order_no"] = order_no.strip()
            if warehouse_to is not None and warehouse_to.strip():
                meta["warehouse_to"] = warehouse_to.strip()
            if warehouse_from is not None and warehouse_from.strip():
                meta["warehouse_from"] = warehouse_from.strip()
            if doc_date is not None and doc_date.strip():
                meta["doc_date"] = doc_date.strip()
            meta["updated_at"] = datetime.now().isoformat(timespec="seconds")

            if outbound_img is not None:
                outbound_img.convert("RGB").save(target / "outbound.png", format="PNG")
            if received_img is not None:
                received_img.convert("RGB").save(target / "received.png", format="PNG")
            reg_path = target / "regions.json"
            if clear_regions:
                reg_path.unlink(missing_ok=True)
            elif regions is not None:
                reg_path.write_text(
                    json.dumps(regions, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            meta_path.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return self._custom_summary(target, meta)

    def delete_custom(self, doc_id: str) -> str:
        """Delete a custom order directory safely from disk."""
        with self._lock:
            target = self._safe_dir(self.custom_dir, doc_id)
            if not target.is_dir():
                raise KeyError(f"未找到自定义单据：{doc_id!r}")
            shutil.rmtree(target)
            return doc_id
