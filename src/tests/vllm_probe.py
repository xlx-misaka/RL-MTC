"""Isolated two-step GRPO benchmark. Run with modal run -m src.tests.vllm_probe."""

import os
import time
import uuid
from pathlib import Path

import modal

from src.modal_app import APP_DIR, GPU_IMAGE, VOLUME_NAME
from src.train.launch import ENGINES

app = modal.App("rl-mtc-vllm-probe")
volume = modal.Volume.from_name(VOLUME_NAME)


@app.function(image=GPU_IMAGE, gpu="L40S", cpu=8, memory=65536, timeout=480,
              volumes={"/vol": volume}, scaledown_window=2)
def probe(parent: str, engine: str):
    from src.train.checkpoint import record_settings
    from src.train.launch import launch, plan, prepare_data

    os.chdir(APP_DIR)
    volume.reload()
    model = Path("/vol/outputs/pilot") / parent / "sft/merged"
    if not (model / ".merged.json").is_file():
        raise ValueError("Missing completed merged SFT")
    run = Path("/vol/outputs/probes") / f"{engine}-{uuid.uuid4().hex[:8]}"
    print(f"Probe {run} | model={model}", flush=True)
    prepare_data(Path("/vol/data/vtool"), run / "prepared", "grpo", False, 2000)
    args, meta = plan("pilot", "40", model, run, "grpo", 2000, engine=engine)
    args.update(max_steps=2, save_strategy="no", save_steps=2)
    meta.update(steps=2, probe_parent=parent)
    record_settings(args, meta)
    os.environ.update(SWANLAB_MODE="disabled", LOG_LEVEL="WARNING", CUDA_VISIBLE_DEVICES="0")
    start = time.monotonic()
    try:
        launch("grpo", args, meta, False)
    finally:
        volume.commit()
    return str(run), time.monotonic() - start


@app.local_entrypoint()
def main(parent: str = "20261221-1850-pilot-a758", engine: str = "vllm"):
    if engine not in ENGINES or Path(parent).name != parent or parent == "..":
        raise ValueError("Invalid benchmark options")
    print(probe.remote(parent, engine))
