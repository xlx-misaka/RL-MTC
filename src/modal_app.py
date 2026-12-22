"""Modal serverless GPU runner for RL-MTC.

Persists data, model weights, and training/evaluation outputs in a Modal Volume
so data preparation and downloads run on cheap CPU containers before starting GPUs.
See docs/modal.md for step-by-step commands.
"""

from __future__ import annotations

import os
import subprocess
import threading
import tempfile
import time
import uuid
from pathlib import Path

import modal

from src.prep.sources import RUNTIME_FILES, SOURCE_DIRS
from src.weights import PLANNER, READER, check_planner_path
from src.train.launch import CONFIG as TRAINING_CONFIG, grpo_overrides, resolve_engine

APP_NAME = "rl-mtc"
VOLUME_NAME = "rlmtc-state"
VOLUME_MOUNT = "/vol"
APP_DIR = "/app"


# Modal calls this predicate for relative directories as well as files.
def ignore_upload(path: Path) -> bool:
    if path.as_posix() not in SOURCE_DIRS and path.as_posix() not in RUNTIME_FILES:
        return True
    return path.is_symlink() or path.parent.is_symlink()


MODEL_ALIASES = {
    "4b": PLANNER,
    "8b": READER,
}

app = modal.App(APP_NAME)
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Modal imports src.modal_app before _link_volume() changes directory.
COMMON_ENV = {
    "PYTHONPATH": APP_DIR,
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


def resolve_model_dir(model: str) -> str:
    key = model.strip().lower()
    return MODEL_ALIASES.get(key, model.strip())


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
    check_planner_path(resolve_model_dir(model))
    return [
        "bash",
        "src/train/run.sh",
        stage,
        "--model",
        resolve_model_dir(model),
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
    batch_size: int = 1,
    image_tokens: int = 0,
    max_new_tokens: int = 512,
    resume: bool = False,
    reader: str = "",
    text_ablation: bool = False,
) -> list[str]:
    if reader:
        cmd = [
            "python",
            "-m",
            "src.evaluation.collab",
            "--planner",
            resolve_model_dir(model),
            "--reader",
            resolve_model_dir(reader),
        ]
    else:
        cmd = ["python", "-m", "src.evaluation.single", "--model", resolve_model_dir(model)]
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
    _run_checked(["python", "src/prep/fetch.py"])
    _run_checked(["python", "src/prep/build.py"])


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
            _run_checked(["python", "src/weights/download_8b.py", "--workers", str(workers)])
        elif item == "4b":
            _run_checked(
                [
                    "python",
                    "src/weights/download_4b.py",
                    "--workers",
                    str(workers),
                    "--revision",
                    revision_4b,
                ]
            )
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
    _run_checked(["python", "-m", "unittest", "src.tests.test_profiles"], env=env)
    _run_checked(["python", "-m", "src.tests.test_monitor"], env=env)
    _run_checked(["python", "-m", "src.tests.check_weights", "--model", model_dir], env=env)
    if Path("data/vtool/grpo.jsonl").is_file():
        _run_checked(["python", "-m", "src.tests.check", "--swift"], env=env)
        _run_checked(["python", "-m", "src.tests.test_turn"], env=env)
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
    resume: str = "",
    init_from_sft: str = "",
    isolate_sft: bool = False,
    resample: bool = False,
    micro_batch: int = 0,
    overrides: dict[str, int] | None = None,
    swanlab_mode: str = "offline",
    swanlab_project: str = "RL-MTC",
    swanlab_name: str = "",
) -> None:
    if swanlab_mode == "online" and not os.environ.get("SWANLAB_API_KEY", "").strip():
        raise ValueError("The Modal Secret must contain SWANLAB_API_KEY")
    import torch

    _link_volume()
    count = torch.cuda.device_count()
    if count != 1:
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
    if resume:
        env["RESUME"] = resume
    cmd = build_train_cmd(stage, model, memory=memory, engine=engine)
    if isolate_sft:
        cmd.append("--isolate-sft")
    if micro_batch:
        cmd.extend(["--micro-batch", str(micro_batch)])
    for key, value in grpo_overrides(stage, **(overrides or {})).items():
        cmd.extend(["--" + key.replace("_", "-"), str(value)])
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
    batch_size: int = 4,
    image_tokens: int = 0,
    max_new_tokens: int = 512,
    resume: bool = False,
    text_ablation: bool = False,
    out: str = "outputs/eval/result.jsonl",
) -> None:
    _link_volume()
    # Limit CPU image preprocessing to the cores requested by this function.
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    if validation_run:
        _run_checked(
            [
                "python",
                "-m",
                "src.evaluation.validate",
                "--run",
                validation_run,
                "--split", split,
                "--model",
                resolve_model_dir(model),
                "--limit",
                str(limit),
                "--interval",
                str(interval),
                "--prefix", str(prefix),
                "--max-new-tokens", str(max_new_tokens),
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


@app.local_entrypoint()
def main(
    task: str = "preflight",
    run_dir: str = "",
    interval: int = 0,
    prefix: int = 0,
    gpu: str = "L40S",
    memory: int = 0,
    models: str = "4b",
    model: str = "4b",
    planner: str = "4b",
    reader: str = "8b",
    workers: int = 8,
    revision_4b: str = "",
    stage: str = "smoke",
    engine: str = "",
    image_tokens: int = 0,
    adapter: str = "",
    split: str = "chart_val",
    limit: int = 0,
    direct: bool = False,
    batch_size: int = 4,
    max_new_tokens: int = 512,
    resume: str = "",
    init_from_sft: str = "",
    isolate_sft: bool = False,
    resample: bool = False,
    micro_batch: int = 0,
    grpo_micro_batch: int = 0,
    grpo_rank: int = 0,
    pilot_steps: int = 0,
    resume_eval: bool = False,
    text_ablation: bool = False,
    out: str = "",
    swanlab_mode: str = "auto",
    swanlab_project: str = "RL-MTC",
    swanlab_name: str = "",
    swanlab_secret: str = "",
    hf_secret: str = "",
) -> None:
    if task == "prep":
        prep_data.remote()
    elif task == "download":
        fn = download_models
        if hf_secret:
            fn = fn.with_options(secrets=[modal.Secret.from_name(hf_secret)])
        fn.remote(models=models, workers=workers, revision_4b=revision_4b)
    elif task == "preflight":
        _with_runtime(preflight_job, gpu=gpu, hf_secret=hf_secret).remote(model=model)
    elif task == "train":
        if engine:
            resolve_engine(engine)
        if isolate_sft and stage == "smoke":
            raise ValueError("SFT isolation requires pilot or full")
        if resume and init_from_sft:
            raise ValueError("Choose --resume or --init-from-sft")
        check_planner_path(resolve_model_dir(model))
        swanlab_mode = resolve_swanlab_mode(swanlab_mode, swanlab_secret)
        overrides = grpo_overrides(stage, grpo_micro_batch, grpo_rank, pilot_steps)
        if micro_batch and str(micro_batch) not in TRAINING_CONFIG["generation_batch_by_micro"]:
            raise ValueError("Unsupported --micro-batch")
        if memory and str(memory) not in TRAINING_CONFIG["hardware"]:
            raise ValueError("Unsupported per-GPU --memory tier")
        if stage not in TRAINING_CONFIG["stages"]:
            raise ValueError("Unknown training stage")
        if ":" in gpu and gpu.split(":")[-1] != "1":
            raise ValueError("Training requires one GPU")
        # --detach keeps the App alive. A synchronous .remote() input can
        # still be cancelled when its caller disconnects. Match Modal CLI's
        # detached function path: submit durably, then wait for the result.
        call = _with_runtime(
            train_job, gpu=gpu, swanlab_secret=swanlab_secret, hf_secret=hf_secret
        ).spawn(
            # Modal replays this same input on preemption. New submissions get a new ID.
            job_id=uuid.uuid4().hex,
            stage=stage,
            engine=engine,
            model=model,
            memory=memory,
            image_tokens=image_tokens,
            resume=resume,
            init_from_sft=init_from_sft,
            isolate_sft=isolate_sft,
            resample=resample,
            micro_batch=micro_batch,
            overrides=overrides,
            swanlab_mode=swanlab_mode,
            swanlab_project=swanlab_project,
            swanlab_name=swanlab_name,
        )
        print(f"[SUBMITTED] {stage} | call={call.object_id}", flush=True)
        call.get()
    elif task == "validate":
        if not run_dir:
            raise ValueError("Specify --run-dir from the READY log")
        if min(limit, prefix, interval) < 0 or min(max_new_tokens, batch_size) < 1:
            raise ValueError("Invalid validation parameters")
        if prefix > (limit or 128) or (0 < prefix < (limit or 128) and prefix % batch_size):
            raise ValueError("--prefix must fit the selection and end on a batch boundary")
        call = _with_runtime(eval_job, gpu=gpu, hf_secret=hf_secret).spawn(
            prefix=prefix,
            max_new_tokens=max_new_tokens,
            validation_run=run_dir,
            model=model,
            limit=limit or 128,
            split=split,
            interval=interval,
            batch_size=batch_size,
        )
        print(f"[SUBMITTED] {task} {split} | call={call.object_id}", flush=True)
        call.get()
    elif task in {"eval", "collab"}:
        collab = task == "collab"
        if collab and not reader.strip():
            raise ValueError("Collaborative evaluation requires a reader")
        output = f"outputs/collab/{split}" if collab else f"outputs/eval/{split}.jsonl"
        call = _with_runtime(eval_job, gpu=gpu, hf_secret=hf_secret).spawn(
            model=planner if collab else model,
            reader=reader if collab else "",
            adapter=adapter,
            split=split,
            limit=limit,
            direct=direct and not collab,
            batch_size=batch_size,
            image_tokens=image_tokens,
            max_new_tokens=max_new_tokens,
            resume=resume_eval,
            text_ablation=text_ablation and collab,
            out=out or output,
        )
        print(f"[SUBMITTED] {task} {split} | call={call.object_id}", flush=True)
        call.get()
    else:
        raise ValueError(
            f"Unknown --task '{task}'. Choose one of: prep, download, preflight, train, validate, eval, collab."
        )
