"""Seeds, environment logging, atomic file writes, ETA printing."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

_LOGGED_PACKAGES = [
    "torch", "transformers", "numpy", "pandas", "pyarrow", "scikit-learn",
    "matplotlib", "pyyaml", "datasets", "accelerate",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=5)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                               text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return None


def environment_info() -> dict[str, Any]:
    versions = {}
    for pkg in _LOGGED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    info: dict[str, Any] = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "git_commit": git_commit(),
    }
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def write_json_atomic(path: str | os.PathLike, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def write_run_metadata(out_dir: str | os.PathLike, cfg: dict, extra: dict | None = None,
                       name: str = "run_meta.json") -> Path:
    """Store resolved config + library versions next to every result."""
    meta = {"environment": environment_info(), "config": cfg}
    if hasattr(cfg, "fingerprint"):
        meta["config_fingerprint"] = cfg.fingerprint()
    if extra:
        meta.update(extra)
    path = Path(out_dir) / name
    write_json_atomic(path, meta)
    return path


class Progress:
    """Minimal progress/ETA printer (works in Colab, Kaggle and terminals)."""

    def __init__(self, total: int, desc: str = "", every_s: float = 30.0):
        self.total, self.desc, self.every_s = total, desc, every_s
        self.done = 0
        self.t0 = time.time()
        self._last = 0.0

    def update(self, n: int, force: bool = False) -> None:
        self.done += n
        now = time.time()
        if force or now - self._last >= self.every_s or self.done >= self.total:
            self._last = now
            el = now - self.t0
            rate = self.done / el if el > 0 else 0.0
            eta = (self.total - self.done) / rate if rate > 0 else float("nan")
            print(f"[{self.desc}] {self.done}/{self.total} | {rate:.1f}/s | "
                  f"elapsed {el/60:.1f} min | ETA {eta/60:.1f} min", flush=True)

    @property
    def elapsed_s(self) -> float:
        return time.time() - self.t0
