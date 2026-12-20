"""Modal serverless GPU runner for RL-MTC.

Persists data, model weights, and training/evaluation outputs in a Modal Volume
so data preparation and downloads run on cheap CPU containers before starting GPUs.
See docs/modal.md for step-by-step commands.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import modal

APP_NAME = "rl-mtc"
VOLUME_NAME = "rlmtc-state"
VOLUME_MOUNT = "/vol"
APP_DIR = "/app"
IGNORE_PATTERNS = [
    ".git",
    ".venv",
    "__pycache__",
    "*.pyc",
    "data",
    "models",
    "outputs",
    "dist",
    "docs/*.pptx",
]
MODEL_ALIASES = {
    "4b": "models/Qwen3-VL-4B-Instruct",
    "8b": "models/Qwen3-VL-8B-Instruct",
}

app = modal.App(APP_NAME)
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

CPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates")
    .uv_sync(extras=["hub"], frozen=True)
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(".", APP_DIR, ignore=IGNORE_PATTERNS)
)

GPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "git", "ca-certificates", "build-essential")
    .uv_sync(extras=["gpu"], frozen=True)
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(".", APP_DIR, ignore=IGNORE_PATTERNS)
)


def resolve_model_dir(model: str) -> str:
    key = model.strip().lower()
    return MODEL_ALIASES.get(key, model.strip())


def gpu_ids_for_count(count: int) -> str:
    if count not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported GPU count: {count}. Expected 1, 2, 4, or 8.")
    return ",".join(str(i) for i in range(count))


def build_train_cmd(
    stage: str,
    model: str,
    strategy: str = "grpo",
    engine: str = "auto",
    gpus: str = "0",
) -> list[str]:
    return [
        "bash",
        "train/run.sh",
        stage,
        "--model",
        resolve_model_dir(model),
        "--gpus",
        gpus,
        "--strategy",
        strategy,
        "--engine",
        engine,
    ]


def build_eval_cmd(
    model: str,
    out: str,
    adapter: str = "",
    split: str = "chart_val",
    limit: int = 0,
    direct: bool = False,
    batch_size: int = 1,
    image_tokens: int = 0,
    max_new_tokens: int = 512,
    resume: bool = False,
) -> list[str]:
    cmd = [
        "python",
        "train/eval.py",
        "--model",
        resolve_model_dir(model),
        "--split",
        split,
        "--limit",
        str(limit),
        "--batch-size",
        str(batch_size),
        "--max-new-tokens",
        str(max_new_tokens),
        "--system",
        "",
        "--out",
        out,
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if direct:
        cmd.append("--direct")
    if image_tokens > 0:
        cmd.extend(["--image-tokens", str(image_tokens)])
    if resume:
        cmd.append("--resume")
    return cmd


def build_collab_cmd(
    out: str,
    planner: str = "4b",
    reader: str = "8b",
    adapter: str = "",
    split: str = "chart_val",
    limit: int = 0,
    batch_size: int = 1,
    image_tokens: int = 0,
    max_new_tokens: int = 512,
    resume: bool = False,
) -> list[str]:
    cmd = [
        "python",
        "train/eval_collab.py",
        "--planner",
        resolve_model_dir(planner),
        "--reader",
        resolve_model_dir(reader),
        "--split",
        split,
        "--limit",
        str(limit),
        "--batch-size",
        str(batch_size),
        "--max-new-tokens",
        str(max_new_tokens),
        "--system",
        "",
        "--out",
        out,
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if image_tokens > 0:
        cmd.extend(["--image-tokens", str(image_tokens)])
    if resume:
        cmd.append("--resume")
    return cmd


def _link_volume() -> None:
    VOLUME.reload()
    vol = Path(VOLUME_MOUNT)
    app_root = Path(APP_DIR)
    for name in ("data", "models", "outputs"):
        target = vol / name
        target.mkdir(parents=True, exist_ok=True)
        link = app_root / name
        if link.is_symlink():
            if link.resolve() != target.resolve():
                link.unlink()
                link.symlink_to(target)
        elif link.exists():
            raise RuntimeError(f"Expected symlink slot at {link}, found real path")
        else:
            link.symlink_to(target)
    os.chdir(APP_DIR)


def _run_checked(
    cmd: list[str],
    env: dict[str, str] | None = None,
    commit_interval: int = 600,
) -> None:
    stop = threading.Event()

    def periodic_commit() -> None:
        while not stop.wait(commit_interval):
            try:
                VOLUME.commit()
            except Exception as exc:
                print(f"[MODAL] Periodic volume commit warning: {exc}", flush=True)

    worker = threading.Thread(target=periodic_commit, daemon=True)
    worker.start()
    print(f"[MODAL] Running: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        stop.set()
        worker.join(timeout=5)
        VOLUME.commit()
        print("[MODAL] Volume committed.", flush=True)


@app.function(
    image=CPU_IMAGE,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={VOLUME_MOUNT: VOLUME},
)
def prep_data(table_repeat: int = 3) -> None:
    _link_volume()
    _run_checked(["python", "prep/fetch.py"])
    _run_checked(["python", "prep/build.py", "--table-repeat", str(table_repeat)])


@app.function(
    image=CPU_IMAGE,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={VOLUME_MOUNT: VOLUME},
)
def download_models(
    models: str = "4b",
    workers: int = 8,
    revision_4b: str = "",
) -> None:
    _link_volume()
    targets = [m.strip().lower() for m in models.split(",") if m.strip()]
    if not targets:
        raise ValueError("No models requested. Use e.g. --models 4b,8b")
    for item in targets:
        if item == "8b":
            _run_checked(["python", "train/model.py", "--workers", str(workers)])
        elif item == "4b":
            from huggingface_hub import HfApi, snapshot_download

            repo_id = "Qwen/Qwen3-VL-4B-Instruct"
            local_dir = resolve_model_dir("4b")
            revision = revision_4b or None
            print(f"[MODAL] Downloading {repo_id} -> {local_dir}", flush=True)
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                revision=revision,
            )
            sha = HfApi().model_info(repo_id=repo_id, revision=revision).sha
            rev_file = Path(local_dir) / ".modal_revision.txt"
            rev_file.write_text(f"{sha}\n", encoding="utf-8")
            print(f"[MODAL] Saved 4B revision: {sha}", flush=True)
            VOLUME.commit()
        else:
            raise ValueError(f"Unsupported model alias: {item}. Use 4b, 8b, or 4b,8b.")


@app.function(
    image=GPU_IMAGE,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=1800,
    volumes={VOLUME_MOUNT: VOLUME},
)
def preflight_job(model: str = "4b") -> None:
    _link_volume()
    model_dir = resolve_model_dir(model)
    env = {**os.environ, "MODEL": model_dir}
    _run_checked(["nvidia-smi"], env=env)
    _run_checked(["python", "-m", "unittest", "tests.test_profiles"], env=env)
    _run_checked(["python", "-m", "tests.test_monitor"], env=env)
    _run_checked(["python", "-m", "tests.check_weights", "--model", model_dir], env=env)
    if Path("data/vtool/smoke_32.jsonl").is_file():
        _run_checked(["python", "-m", "tests.check", "--swift"], env=env)
        _run_checked(["python", "-m", "tests.test_turn"], env=env)
    else:
        print(
            "[MODAL] Skipping data-dependent checks (data/vtool/smoke_32.jsonl missing).",
            flush=True,
        )


@app.function(
    image=GPU_IMAGE,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=86400,
    volumes={VOLUME_MOUNT: VOLUME},
)
def train_job(
    stage: str = "smoke",
    model: str = "4b",
    strategy: str = "grpo",
    engine: str = "auto",
    image_tokens: int = 0,
    seqs: int = 0,
    vllm_mem: float = 0.0,
    gen_batch: int = 0,
    resume: str = "",
    wandb_mode: str = "offline",
    wandb_project: str = "RL-MTC",
    wandb_name: str = "",
) -> None:
    import torch

    _link_volume()
    count = torch.cuda.device_count()
    gpus = gpu_ids_for_count(count)
    env = {
        **os.environ,
        "MODEL": resolve_model_dir(model),
        "WANDB_MODE": wandb_mode,
        "WANDB_PROJECT": wandb_project,
    }
    if wandb_name:
        env["WANDB_NAME"] = wandb_name
    if image_tokens > 0:
        env["IMAGE_MAX_TOKEN_NUM"] = str(image_tokens)
    if seqs > 0:
        env["SEQS"] = str(seqs)
    if vllm_mem > 0:
        env["VLLM_MEM"] = str(vllm_mem)
    if gen_batch > 0:
        env["GEN_BATCH"] = str(gen_batch)
    if resume:
        env["RESUME"] = resume
    cmd = build_train_cmd(stage, model, strategy=strategy, engine=engine, gpus=gpus)
    _run_checked(cmd, env=env)


@app.function(
    image=GPU_IMAGE,
    gpu="L40S",
    cpu=8,
    memory=49152,
    timeout=21600,
    volumes={VOLUME_MOUNT: VOLUME},
)
def eval_single_job(
    model: str = "4b",
    adapter: str = "",
    split: str = "chart_val",
    limit: int = 0,
    direct: bool = False,
    batch_size: int = 4,
    image_tokens: int = 0,
    max_new_tokens: int = 512,
    resume: bool = False,
    out: str = "outputs/eval/result.jsonl",
) -> None:
    _link_volume()
    cmd = build_eval_cmd(
        model=model,
        out=out,
        adapter=adapter,
        split=split,
        limit=limit,
        direct=direct,
        batch_size=batch_size,
        image_tokens=image_tokens,
        max_new_tokens=max_new_tokens,
        resume=resume,
    )
    _run_checked(cmd)


@app.function(
    image=GPU_IMAGE,
    gpu="L40S",
    cpu=8,
    memory=49152,
    timeout=21600,
    volumes={VOLUME_MOUNT: VOLUME},
)
def eval_collab_job(
    planner: str = "4b",
    reader: str = "8b",
    adapter: str = "",
    split: str = "chart_val",
    limit: int = 0,
    batch_size: int = 4,
    image_tokens: int = 0,
    max_new_tokens: int = 512,
    resume: bool = False,
    out: str = "outputs/collab/chart_val",
) -> None:
    _link_volume()
    cmd = build_collab_cmd(
        out=out,
        planner=planner,
        reader=reader,
        adapter=adapter,
        split=split,
        limit=limit,
        batch_size=batch_size,
        image_tokens=image_tokens,
        max_new_tokens=max_new_tokens,
        resume=resume,
    )
    _run_checked(cmd)


def _with_runtime(fn, gpu: str, wandb_secret: str = "", hf_secret: str = ""):
    secrets = []
    if wandb_secret:
        secrets.append(modal.Secret.from_name(wandb_secret))
    if hf_secret:
        secrets.append(modal.Secret.from_name(hf_secret))
    opts = {"gpu": gpu}
    if secrets:
        opts["secrets"] = secrets
    return fn.with_options(**opts)


@app.local_entrypoint()
def main(
    task: str = "preflight",
    gpu: str = "L40S",
    models: str = "4b",
    model: str = "4b",
    planner: str = "4b",
    reader: str = "8b",
    workers: int = 8,
    revision_4b: str = "",
    table_repeat: int = 3,
    stage: str = "smoke",
    strategy: str = "grpo",
    engine: str = "auto",
    image_tokens: int = 0,
    seqs: int = 0,
    vllm_mem: float = 0.0,
    gen_batch: int = 0,
    adapter: str = "",
    split: str = "chart_val",
    limit: int = 0,
    direct: bool = False,
    batch_size: int = 4,
    max_new_tokens: int = 512,
    resume: str = "",
    resume_eval: bool = False,
    out: str = "",
    wandb_mode: str = "offline",
    wandb_project: str = "RL-MTC",
    wandb_name: str = "",
    wandb_secret: str = "",
    hf_secret: str = "",
) -> None:
    if task == "prep":
        prep_data.remote(table_repeat=table_repeat)
    elif task == "download":
        fn = download_models
        if hf_secret:
            fn = fn.with_options(secrets=[modal.Secret.from_name(hf_secret)])
        fn.remote(models=models, workers=workers, revision_4b=revision_4b)
    elif task == "preflight":
        _with_runtime(preflight_job, gpu=gpu, hf_secret=hf_secret).remote(model=model)
    elif task == "train":
        _with_runtime(
            train_job, gpu=gpu, wandb_secret=wandb_secret, hf_secret=hf_secret
        ).remote(
            stage=stage,
            model=model,
            strategy=strategy,
            engine=engine,
            image_tokens=image_tokens,
            seqs=seqs,
            vllm_mem=vllm_mem,
            gen_batch=gen_batch,
            resume=resume,
            wandb_mode=wandb_mode,
            wandb_project=wandb_project,
            wandb_name=wandb_name,
        )
    elif task == "eval":
        output = out or f"outputs/eval/{split}.jsonl"
        _with_runtime(eval_single_job, gpu=gpu, hf_secret=hf_secret).remote(
            model=model,
            adapter=adapter,
            split=split,
            limit=limit,
            direct=direct,
            batch_size=batch_size,
            image_tokens=image_tokens,
            max_new_tokens=max_new_tokens,
            resume=resume_eval,
            out=output,
        )
    elif task == "collab":
        output = out or f"outputs/collab/{split}"
        _with_runtime(eval_collab_job, gpu=gpu, hf_secret=hf_secret).remote(
            planner=planner,
            reader=reader,
            adapter=adapter,
            split=split,
            limit=limit,
            batch_size=batch_size,
            image_tokens=image_tokens,
            max_new_tokens=max_new_tokens,
            resume=resume_eval,
            out=output,
        )
    else:
        raise ValueError(
            f"Unknown --task '{task}'. Choose one of: prep, download, preflight, train, eval, collab."
        )
