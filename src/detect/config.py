"""YAML config loading.

One YAML file per experiment. A config may list `_base_: [other.yaml, ...]`
(paths relative to the config file); bases are deep-merged first and the file's
own keys override them. Strings may contain `${VAR}` or `${VAR:-default}`,
which are filled from environment variables, so no path is hard-coded in code.
`DATA_DIR` defaults to `./data` when it is not set.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_DEFAULTS = {"DATA_DIR": "./data"}


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            if name in _DEFAULTS:
                return _DEFAULTS[name]
            raise KeyError(f"Environment variable ${{{name}}} is not set and has no default")
        return _ENV_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    bases = raw.pop("_base_", []) or []
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for b in bases:
        merged = deep_merge(merged, _load_raw((path.parent / b).resolve()))
    return deep_merge(merged, raw)


class Config(dict):
    """A dict with attribute access (cfg.scorer.observer) and dotted get (cfg.get_path('a.b'))."""

    def __getattr__(self, key: str) -> Any:
        try:
            v = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self))

    def fingerprint(self) -> str:
        """Short stable hash of the resolved config (logged with results)."""
        s = json.dumps(self, sort_keys=True, default=str)
        return hashlib.sha256(s.encode()).hexdigest()[:12]


def load_config(path: str | os.PathLike, overrides: dict | None = None) -> Config:
    path = Path(path).resolve()
    raw = _load_raw(path)
    if overrides:
        raw = deep_merge(raw, overrides)
    cfg = Config(_expand_env(raw))
    cfg["_config_path"] = str(path)
    return cfg


def parse_overrides(items: list[str] | None) -> dict:
    """Turn CLI `a.b=value` strings into a nested dict (values parsed as YAML)."""
    out: dict = {}
    for item in items or []:
        key, _, val = item.partition("=")
        cur = out
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return out
