from __future__ import annotations

from pathlib import Path

from detect.config import load_config, parse_overrides

ROOT = Path(__file__).resolve().parents[1]


def test_midterm_config_resolves(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "/drive/x")
    cfg = load_config(ROOT / "configs" / "midterm_raid_qwen3.yaml")
    assert cfg.scorer.observer == "Qwen/Qwen3-1.7B-Base"          # from _base_
    assert cfg.paths.dataset == "/drive/x/datasets/raid_chat_midterm.parquet"
    assert cfg.data.raid.repetition_penalty == "no"               # a string, not a bool
    assert set(cfg.eval.lofo_families) == set(cfg.families)
    assert len(cfg.fingerprint()) == 12


def test_data_dir_default_and_overrides(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    cfg = load_config(ROOT / "configs" / "midterm_raid_qwen3.yaml",
                      parse_overrides(["scorer.batch_size=8", "eval.n_bootstrap=10"]))
    assert cfg.paths.data_dir == "./data"
    assert cfg.scorer.batch_size == 8 and cfg.eval.n_bootstrap == 10
