"""Modal serverless GPU runner for RL-MTC v2.

Persists data, weights, and outputs in a Modal Volume so preparation and
downloads run on CPU containers before launching GPUs.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import modal

from rlmtc.config import (
    COLLAB_EDIT_MODES,
    DEFAULT_COLLAB_BATCH_SIZE,
    DEFAULT_COLLAB_EDIT_MODE,
    DEFAULT_COLLAB_MAX_NEW_TOKENS,
    DEFAULT_EVAL_BATCH_SIZE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_VALIDATE_LIMIT,
    check_planner_path,
    resolve_model_dir,
    validate_batch_boundary,
)
from rlmtc.data.package import RUNTIME_FILES, SOURCE_DIRS
from rlmtc.train.planner import CONFIG as TRAINING_CONFIG
from rlmtc.train.planner import GrpoOverrides, grpo_overrides, resolve_engine

APP_NAME = "rl-mtc"
VOLUME_NAME = "rlmtc-state"
VOLUME_MOUNT = "/vol"
APP_DIR = "/app"


def ignore_upload(path: Path) -> bool:
    """Include only reviewed runtime files and their parent directories."""
    posix = path.as_posix()
    if posix not in SOURCE_DIRS and posix not in RUNTIME_FILES:
        return True
    return path.is_symlink() or path.parent.is_symlink()


app = modal.App(APP_NAME)
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

COMMON_ENV = {
    "RLMTC_ROOT": APP_DIR,
    "PYTHONPATH": f"{APP_DIR}/src",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "PYTHONUNBUFFERED": "1",
}

CPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates")
    .uv_sync(extras=["hub"], frozen=True)
    .env(COMMON_ENV)
    .add_local_dir(".", APP_DIR, ignore=ignore_upload)
)

GPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "git", "ca-certificates", "build-essential")
    .uv_sync(extras=["gpu"], frozen=True)
    .env({**COMMON_ENV, "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(".", APP_DIR, ignore=ignore_upload)
)


def resolve_swanlab_mode(mode: str, secret: str) -> str:
    if mode == "auto":
        return "online" if secret.strip() else "offline"
    if mode not in {"online", "offline", "disabled"}:
        raise ValueError("Choose auto, online, offline or disabled for --swanlab-mode")
    if mode == "online" and not secret.strip():
        raise ValueError(
            "Online SwanLab requires --swanlab-secret containing SWANLAB_API_KEY"
        )
    return mode


def build_train_cmd(
    stage: str,
    model: str,
    memory: int = 0,
    engine: str = "",
) -> list[str]:
    resolved_model = resolve_model_dir(model)
    check_planner_path(resolved_model)
    return [
        "bash",
        "scripts/train.sh",
        stage,
        "--model",
        resolved_model,
        "--memory",
        str(memory) if memory else "auto",
        *(["--engine", resolve_engine(engine)] if engine else []),
    ]


def build_eval_cmd(
    out: str,
    model: str = "4b",
    adapter: str = "",
    split: str = "chart_val",
    limit: int = 0,
    direct: bool = False,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    image_tokens: int = 0,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    resume: bool = False,
    reader: str = "",
    text_ablation: bool = False,
    edit_mode: str = DEFAULT_COLLAB_EDIT_MODE,
) -> list[str]:
    if reader:
        if edit_mode not in COLLAB_EDIT_MODES:
            raise ValueError(f"Unsupported edit_mode: {edit_mode}")
        cmd = [
            "python",
            "-m",
            "rlmtc.eval.collab",
            "--planner",
            resolve_model_dir(model),
            "--reader",
            resolve_model_dir(reader),
        ]
    else:
        cmd = ["python", "-m", "rlmtc.eval.single", "--model", resolve_model_dir(model)]
        if direct:
            cmd.append("--direct")
    cmd.extend(
        [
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
    )
    if adapter:
        cmd.extend(["--adapter", adapter])
    if image_tokens > 0:
        cmd.extend(["--image-tokens", str(image_tokens)])
    if reader:
        cmd.extend(["--edit-mode", edit_mode])
    if reader and text_ablation:
        cmd.append("--text-ablation")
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
    signal = Path(env["RLMTC_COMMIT_FILE"]) if env and "RLMTC_COMMIT_FILE" in env else None

    def periodic_commit() -> None:
        deadline = time.monotonic() + commit_interval
        while not stop.wait(2 if signal else commit_interval):
            requested = signal is not None and signal.exists()
            if not requested and time.monotonic() < deadline:
                continue
            if requested and signal is not None:
                signal.unlink(missing_ok=True)
            deadline = time.monotonic() + commit_interval
            try:
                VOLUME.commit()
                if requested:
                    print("[MODAL] Checkpoint committed.", flush=True)
            except (modal.exception.Error, OSError) as exc:
                deadline = time.monotonic() + 30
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
def prep_data() -> None:
    _link_volume()
    _run_checked(["python", "-m", "rlmtc.data.fetch"])
    _run_checked(["python", "-m", "rlmtc.data.build"])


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
    targets = [item.strip().lower() for item in models.split(",") if item.strip()]
    if not targets:
        raise ValueError("No models requested. Use e.g. --models 4b,8b")
    for item in targets:
        if item not in {"4b", "8b"}:
            raise ValueError(f"Unsupported model alias: {item}. Use 4b, 8b, or 4b,8b.")
        cmd = [
            "python",
            "-m",
            "rlmtc.models.download",
            "--model",
            item,
            "--workers",
            str(workers),
        ]
        if item == "4b" and revision_4b:
            cmd.extend(["--revision", revision_4b])
        _run_checked(cmd)


@app.function(
    image=GPU_IMAGE,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={VOLUME_MOUNT: VOLUME},
)
def cot_sft_job(
    model: str = "4b",
    image_tokens: int = 768,
    batch_size: int = 128,
    n_resample: int = 6,
    max_tokens: int = 256,
) -> None:
    _link_volume()
    _run_checked(
        [
            "python",
            "-m",
            "rlmtc.data.cot",
            "--data",
            "data/vtool",
            "--model",
            resolve_model_dir(model),
            "--image-tokens",
            str(image_tokens),
            "--batch-size",
            str(batch_size),
            "--n-resample",
            str(n_resample),
            "--max-tokens",
            str(max_tokens),
        ]
    )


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
    _run_checked(["bash", "scripts/train.sh", "smoke", "--dry-run"], env=env)
    _run_checked(["python", "scripts/check_weights.py", "--model", model_dir], env=env)
    if Path("data/vtool/grpo.jsonl").is_file():
        _run_checked(["python", "scripts/check_dataset.py", "--swift"], env=env)
        _run_checked(["python", "scripts/smoke_turn.py"], env=env)
    else:
        print(
            "[MODAL] Skipping data-dependent checks (data/vtool/grpo.jsonl missing).",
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
    job_id: str,
    stage: str = "smoke",
    engine: str = "",
    model: str = "4b",
    memory: int = 0,
    image_tokens: int = 0,
    resume_from: str = "",
    init_from_sft: str = "",
    isolate_sft: bool = False,
    resample: bool = False,
    from_base: bool = False,
    micro_batch: int = 0,
    overrides: GrpoOverrides | None = None,
    swanlab_mode: str = "offline",
    swanlab_project: str = "RL-MTC",
    swanlab_name: str = "",
) -> None:
    if swanlab_mode == "online" and not os.environ.get("SWANLAB_API_KEY", "").strip():
        raise ValueError("The Modal Secret must contain SWANLAB_API_KEY")
    import torch

    _link_volume()
    if torch.cuda.device_count() != 1:
        raise ValueError("Training requires one GPU")
    env = {
        **os.environ,
        "MODEL": resolve_model_dir(model),
        "RLMTC_JOB_ID": job_id,
        "SWANLAB_MODE": swanlab_mode,
        "SWANLAB_PROJECT_NAME": swanlab_project,
    }
    if swanlab_name:
        env["SWANLAB_EXPERIMENT_NAME"] = swanlab_name
    if image_tokens > 0:
        env["IMAGE_MAX_TOKEN_NUM"] = str(image_tokens)
    if init_from_sft:
        env["INIT_FROM_SFT"] = init_from_sft
    if resume_from:
        env["RESUME_FROM"] = resume_from
    cmd = build_train_cmd(stage, model, memory=memory, engine=engine)
    if from_base:
        cmd.append("--from-base")
    if isolate_sft:
        cmd.append("--isolate-sft")
    if micro_batch:
        cmd.extend(["--micro-batch", str(micro_batch)])
    for key, value in grpo_overrides(stage, **(overrides or {})).items():
        cmd.extend([f"--{key.replace('_', '-')}", str(value)])
    if resample:
        cmd.append("--resample")
    with tempfile.TemporaryDirectory() as tmp:
        env["RLMTC_COMMIT_FILE"] = str(Path(tmp) / "commit")
        _run_checked(cmd, env=env, commit_interval=120)


@app.function(
    image=GPU_IMAGE,
    gpu="L40S",
    cpu=8,
    memory=49152,
    timeout=21600,
    volumes={VOLUME_MOUNT: VOLUME},
)
def eval_job(
    reader: str = "",
    validation_run: str = "",
    interval: int = 0,
    prefix: int = 0,
    model: str = "4b",
    adapter: str = "",
    split: str = "chart_val",
    limit: int = 0,
    direct: bool = False,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    image_tokens: int = 0,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    resume: bool = False,
    text_ablation: bool = False,
    edit_mode: str = DEFAULT_COLLAB_EDIT_MODE,
    out: str = "outputs/eval/result.jsonl",
) -> None:
    _link_volume()
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    if validation_run:
        _run_checked(
            [
                "python",
                "-m",
                "rlmtc.eval.validate",
                "--run",
                validation_run,
                "--split",
                split,
                "--model",
                resolve_model_dir(model),
                "--limit",
                str(limit),
                "--interval",
                str(interval),
                "--prefix",
                str(prefix),
                "--max-new-tokens",
                str(max_new_tokens),
                "--batch-size",
                str(batch_size),
            ],
            env=env,
            commit_interval=120,
        )
        return
    cmd = build_eval_cmd(
        reader=reader,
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
        text_ablation=text_ablation,
        edit_mode=edit_mode,
    )
    _run_checked(cmd, env=env, commit_interval=120)


def _with_runtime(fn, gpu: str, swanlab_secret: str = "", hf_secret: str = ""):
    secrets = []
    if swanlab_secret:
        secrets.append(modal.Secret.from_name(swanlab_secret))
    if hf_secret:
        secrets.append(modal.Secret.from_name(hf_secret))
    return (
        fn.with_options(gpu=gpu, secrets=secrets)
        if secrets
        else fn.with_options(gpu=gpu)
    )


def _spawn_and_wait(label: str, fn, **kwargs) -> None:
    call = fn.spawn(**kwargs)
    print(f"[SUBMITTED] {label} | call={call.object_id}", flush=True)
    call.get()


@app.local_entrypoint()
def main(
    task: str = "preflight",
    gpu: str = "L40S",
    stage: str = "smoke",
    engine: str = "",
    model: str = "4b",
    planner: str = "4b",
    reader: str = "8b",
    models: str = "4b",
    workers: int = 8,
    revision_4b: str = "",
    memory: int = 0,
    image_tokens: int = 0,
    resume_from: str = "",
    init_from_sft: str = "",
    isolate_sft: bool = False,
    resample: bool = False,
    from_base: bool = False,
    micro_batch: int = 0,
    grpo_micro_batch: int = 0,
    grpo_rank: int = 0,
    pilot_steps: int = 0,
    grpo_lr: str = "",
    grpo_beta: str = "",
    adapter: str = "",
    run_dir: str = "",
    interval: int = 0,
    split: str = "chart_val",
    limit: int = -1,
    prefix: int = 0,
    direct: bool = False,
    batch_size: int = 0,
    max_new_tokens: int = 0,
    resume: bool = False,
    text_ablation: bool = False,
    edit_mode: str = DEFAULT_COLLAB_EDIT_MODE,
    out: str = "",
    swanlab_mode: str = "auto",
    swanlab_secret: str = "",
    swanlab_project: str = "RL-MTC",
    swanlab_name: str = "",
    hf_secret: str = "",
) -> None:
    if task == "prep":
        prep_data.remote()
    elif task == "download":
        if hf_secret:
            download_models.with_options(
                secrets=[modal.Secret.from_name(hf_secret)]
            ).remote(models=models, workers=workers, revision_4b=revision_4b)
        else:
            download_models.remote(
                models=models, workers=workers, revision_4b=revision_4b
            )
    elif task == "preflight":
        _with_runtime(preflight_job, gpu=gpu, hf_secret=hf_secret).remote(model=model)
    elif task == "cot-sft":
        _spawn_and_wait(
            "cot-sft",
            _with_runtime(cot_sft_job, gpu=gpu, hf_secret=hf_secret),
            model=model,
            image_tokens=image_tokens or 768,
            batch_size=batch_size or 128,
            max_tokens=max_new_tokens or 256,
        )
    elif task == "train":
        if resume_from and init_from_sft:
            raise ValueError("Choose --resume-from or --init-from-sft")
        if from_base and (init_from_sft or isolate_sft):
            raise ValueError("--from-base cannot be combined with --init-from-sft or --isolate-sft")
        if resume_from and engine:
            raise ValueError("Resume inherits the checkpoint engine; omit --engine")
        if stage not in TRAINING_CONFIG["stages"]:
            raise ValueError("Stage must be smoke, pilot or full")
        if isolate_sft and stage == "smoke":
            raise ValueError("SFT isolation requires pilot or full")
        if micro_batch and str(micro_batch) not in TRAINING_CONFIG["generation_batch_by_micro"]:
            raise ValueError("Unsupported --micro-batch")
        if memory and str(memory) not in TRAINING_CONFIG["hardware"]:
            raise ValueError("Unsupported per-GPU --memory tier")
        if ":" in gpu and gpu.split(":")[-1] != "1":
            raise ValueError("Training requires one GPU")
        resolved_engine = resolve_engine(engine) if engine else ""
        check_planner_path(resolve_model_dir(model))
        overrides = grpo_overrides(
            stage, grpo_micro_batch, grpo_rank, pilot_steps, grpo_lr, grpo_beta
        )
        resolved_mode = resolve_swanlab_mode(swanlab_mode, swanlab_secret)
        _spawn_and_wait(
            stage,
            _with_runtime(
                train_job,
                gpu=gpu,
                swanlab_secret=swanlab_secret,
                hf_secret=hf_secret,
            ),
            job_id=uuid.uuid4().hex,
            stage=stage,
            engine=resolved_engine,
            model=model,
            memory=memory,
            image_tokens=image_tokens,
            resume_from=resume_from,
            init_from_sft=init_from_sft,
            isolate_sft=isolate_sft,
            resample=resample,
            from_base=from_base,
            micro_batch=micro_batch,
            overrides=overrides,
            swanlab_mode=resolved_mode,
            swanlab_project=swanlab_project,
            swanlab_name=swanlab_name,
        )
    elif task == "validate":
        if not run_dir:
            raise ValueError("Pass --run-dir pointing to the GRPO directory")
        resolved_limit = DEFAULT_VALIDATE_LIMIT if limit < 0 else limit
        resolved_batch_size = batch_size or DEFAULT_EVAL_BATCH_SIZE
        resolved_max_tokens = max_new_tokens or DEFAULT_MAX_NEW_TOKENS
        if (
            resolved_limit < 0
            or interval < 0
            or resolved_batch_size < 1
            or resolved_max_tokens < 1
        ):
            raise ValueError("Invalid validation parameters")
        validate_batch_boundary(prefix, resolved_limit, resolved_batch_size)
        _spawn_and_wait(
            f"{task} {split}",
            _with_runtime(eval_job, gpu=gpu, hf_secret=hf_secret),
            prefix=prefix,
            max_new_tokens=resolved_max_tokens,
            validation_run=run_dir,
            split=split,
            model=model,
            limit=resolved_limit,
            interval=interval,
            batch_size=resolved_batch_size,
        )
    elif task in {"eval", "collab"}:
        collab = task == "collab"
        if collab and not reader.strip():
            raise ValueError("Collaborative evaluation requires a reader")
        if collab and edit_mode not in COLLAB_EDIT_MODES:
            raise ValueError(f"--edit-mode must be one of {COLLAB_EDIT_MODES}")
        resolved_limit = 0 if limit < 0 else limit
        resolved_batch_size = batch_size or (
            DEFAULT_COLLAB_BATCH_SIZE if collab else DEFAULT_EVAL_BATCH_SIZE
        )
        resolved_max_tokens = max_new_tokens or (
            DEFAULT_COLLAB_MAX_NEW_TOKENS if collab else DEFAULT_MAX_NEW_TOKENS
        )
        if resolved_limit < 0 or resolved_batch_size < 1 or resolved_max_tokens < 1:
            raise ValueError("Invalid evaluation parameters")
        output = f"outputs/collab/{split}" if collab else f"outputs/eval/{split}.jsonl"
        _spawn_and_wait(
            f"{task} {split}",
            _with_runtime(eval_job, gpu=gpu, hf_secret=hf_secret),
            model=planner if collab else model,
            reader=reader if collab else "",
            adapter=adapter,
            split=split,
            limit=resolved_limit,
            direct=direct and not collab,
            batch_size=resolved_batch_size,
            image_tokens=image_tokens,
            max_new_tokens=resolved_max_tokens,
            resume=resume,
            text_ablation=text_ablation and collab,
            edit_mode=edit_mode if collab else DEFAULT_COLLAB_EDIT_MODE,
            out=out or output,
        )
    else:
        raise ValueError(
            f"Unknown --task '{task}'. Choose one of: prep, download, preflight, cot-sft, train, validate, eval, collab."
        )
