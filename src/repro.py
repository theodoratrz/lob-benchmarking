"""
Seeding, determinism settings and run metadata.

Call `set_seed` at the start of every run, before any model or DataLoader
is built. On CUDA it must run before the first CUDA call, because
CUBLAS_WORKSPACE_CONFIG is read when cuBLAS initialises.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

LIBRARIES = ["numpy", "pandas", "pyarrow", "pyspark", "torch", "scikit-learn",
             "xgboost", "lightgbm", "pyyaml", "matplotlib"]


def set_seed(seed: int, threads: int | None = None, use_torch: bool = False) -> None:
    """
    Seed Python and NumPy; with use_torch, also seed PyTorch and turn on its
    deterministic mode.

    Classical runs must not import torch: on macOS, torch's OpenMP runtime and
    the one bundled with LightGBM/XGBoost crash when loaded in one process.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    if not use_torch:
        return
    import torch
    torch.manual_seed(seed)                 # also seeds all CUDA devices
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if threads:
        torch.set_num_threads(threads)


def torch_generator(seed: int):
    """Generator for DataLoader shuffling, independent of the global RNG."""
    import torch
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: derive NumPy/random seeds from torch's per-worker seed."""
    import torch
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_status_lines() -> list[str] | None:
    """`git status --porcelain --untracked-files=no`, one entry per modified tracked file."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line for line in out.splitlines() if line.strip()]


def _java_version() -> str | None:
    try:
        out = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr
        return out.splitlines()[0] if out else None
    except OSError:
        return None


def file_sha256(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment() -> dict:
    """Hardware, OS, library versions and code version for a run's metrics.json."""
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "java": _java_version(),
        "libraries": {lib: _version(lib) for lib in LIBRARIES},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        # The modified tracked files themselves (untracked files are not listed).
        "git_status": git_status_lines(),
        "uv_lock_sha256": file_sha256("uv.lock"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    torch = sys.modules.get("torch")      # report on torch only if this run used it
    if torch is not None:
        env["torch_threads"] = torch.get_num_threads()
        env["torch_deterministic"] = torch.are_deterministic_algorithms_enabled()
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["cuda"] = torch.version.cuda
            env["cudnn"] = torch.backends.cudnn.version()
            env["gpu"] = torch.cuda.get_device_name(0)
            env["nvidia_driver"] = _nvidia_driver()
    return env


def _version(lib: str) -> str | None:
    try:
        return md.version(lib)
    except md.PackageNotFoundError:
        return None


def _cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor()


def _nvidia_driver() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None
