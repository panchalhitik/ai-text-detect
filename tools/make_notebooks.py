"""Generate the thin notebook wrappers (run: python tools/make_notebooks.py)."""
import json
from pathlib import Path


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


COLAB_SETUP = r'''
# --- Settings -------------------------------------------------------------------
REPO_URL = "https://github.com/panchalhitik/ai-text-detect.git"   # <- set once
BRANCH = "main"
CONFIG = "__CONFIG__"

import os, subprocess
from google.colab import drive, userdata
drive.mount("/content/drive")
os.environ["DATA_DIR"] = "/content/drive/MyDrive/ai-text-detect"
os.makedirs(os.environ["DATA_DIR"], exist_ok=True)

# Tokens come from Colab Secrets (key icon on the left). Never printed or written to disk.
for key in ("HF_TOKEN", "GITHUB_TOKEN"):
    try:
        os.environ[key] = userdata.get(key)
    except Exception:
        pass

repo = "/content/ai-text-detect"
url = REPO_URL
if os.environ.get("GITHUB_TOKEN"):   # private repo
    url = REPO_URL.replace("https://", f"https://{os.environ['GITHUB_TOKEN']}@")
def git(*args):
    # errors are reported without the command line, so a token in the URL is never shown
    if subprocess.run(["git", *args], capture_output=True).returncode != 0:
        raise RuntimeError(f"git {args[0] if args[0] != '-C' else args[2]} failed "
                           "(check REPO_URL / GITHUB_TOKEN)")

if not os.path.exists(repo):
    git("clone", "-q", "-b", BRANCH, url, repo)
    git("-C", repo, "remote", "set-url", "origin", REPO_URL)   # do not keep the token
else:
    git("-C", repo, "pull", "-q", url, BRANCH)
%cd {repo}
!git log --oneline -1
# Lower-bound pins only: Colab's own torch build is kept.
!pip install -q -e .
# An editable install is only picked up by *new* Python processes (the !python scripts).
# Make it importable in this already-running kernel too:
import sys
if f"{repo}/src" not in sys.path:
    sys.path.insert(0, f"{repo}/src")
'''

colab02 = nb([
    ("markdown", """
# 02 - Feature extraction on a T4 (resumable)

Runs the frozen observer/performer pair over the dataset and writes per-token arrays
in Parquet shards to Google Drive. **If the session disconnects, run all cells again:
finished shards are skipped.**

Before the first run, put `datasets/raid_chat_midterm.parquet` in
`MyDrive/ai-text-detect/` (built on the laptop by `scripts/prepare_data.py`).
On Kaggle, set `DATA_DIR` to a folder under `/kaggle/working` instead of mounting Drive.
"""),
    ("code", """
!nvidia-smi
import torch
free, total = torch.cuda.mem_get_info()
print(f"GPU: {torch.cuda.get_device_name(0)} | free VRAM {free/2**30:.1f} / {total/2**30:.1f} GiB")
"""),
    ("code", COLAB_SETUP.replace("__CONFIG__", "configs/midterm_raid_qwen3.yaml")),
    ("code", """
import pandas as pd
from detect.config import load_config
cfg = load_config(CONFIG)
df = pd.read_parquet(cfg["paths"]["dataset"])
print(len(df), "texts")
print(df.groupby(["model", "split"]).size().unstack(fill_value=0))
"""),
    ("markdown", """
## 1. Timing run on 200 texts
Writes to a separate `*_limit200` folder. Read the throughput, then check the ETA below
before starting the full run.
"""),
    ("code", """
!python scripts/extract.py --config {CONFIG} --limit 200
"""),
    ("code", """
import json
from pathlib import Path
feat_root = Path(cfg["paths"]["features_dir"])
t = json.loads((feat_root / f"{cfg['scorer']['name']}_limit200" / "timing.json").read_text())
run = t["runs"][-1]
per_text = run["seconds"] / run["texts"]
print(f"{per_text:.3f} s/text -> ETA for {len(df)} texts: {per_text * len(df) / 60:.0f} min "
      "(short texts run faster than this sample's average; model loading not included)")
"""),
    ("markdown", "## 2. Full run (resumable; re-run this cell after a disconnect)"),
    ("code", """
!python scripts/extract.py --config {CONFIG}
"""),
    ("code", """
# GPU budget tracking: all extraction time recorded for this scorer on Drive
total = 0.0
for d in feat_root.glob(f"{cfg['scorer']['name']}*"):
    p = d / "timing.json"
    if p.exists():
        s = sum(r["seconds"] for r in json.loads(p.read_text())["runs"])
        total += s
        print(f"{d.name}: {s/60:.1f} min")
print(f"GPU time used for extraction so far: {total/3600:.2f} h (budget ~10 h total)")
shards = sorted((feat_root / cfg["scorer"]["name"] / "shards").glob("*.parquet"))
print(len(shards), "shards on Drive")
"""),
    ("markdown", """
Next: download `MyDrive/ai-text-detect/features/<scorer>/` to the laptop folder
`data/features/<scorer>/` and run `notebooks/laptop_04_classify_and_report.ipynb`.
"""),
])

laptop04 = nb([
    ("markdown", """
# 04 - Classifiers, thresholds, table and chart (laptop CPU)

Needs `data/datasets/raid_chat_midterm.parquet` and the feature shards in
`data/features/<scorer>/shards/` (downloaded from Drive). Run from the repo root with
the project's virtual environment as kernel.
"""),
    ("code", """
import os
from pathlib import Path
os.chdir(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd())
CONFIG = "configs/midterm_raid_qwen3.yaml"
"""),
    ("code", "!python scripts/train_eval.py --config {CONFIG}"),
    ("code", "!python scripts/report.py --config {CONFIG}"),
    ("code", """
from IPython.display import Image, Markdown, display
from detect.config import load_config
res = Path(load_config(CONFIG)["paths"]["results_dir"])
display(Markdown((res / "results_table.md").read_text(encoding="utf-8")))
display(Image(res / "tpr_at_1pct_fpr.png"))
"""),
])

colab01 = nb([
    ("markdown", """
# 01 - Self-generated texts (Phase 2) on a T4, resumable

Generates one text per prompt with Llama 3.2 3B Instruct, Qwen3 4B and Gemma 3 1B IT from
the titles of 1,500 human texts of the RAID subset, cleans them, and extracts the scorer
features. **If the session disconnects, run all cells again (skip the timing cell): finished
shards are skipped.**

Needs: `HF_TOKEN` in Colab Secrets (with access to the gated Llama and Gemma repos),
`GITHUB_TOKEN`, and `MyDrive/ai-text-detect/datasets/raid_chat_midterm.parquet`.
"""),
    ("code", """
!nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
"""),
    ("code", COLAB_SETUP.replace("__CONFIG__", "configs/phase2_selfgen.yaml")),
    ("code", """
# Can this token download every generator? (gated repos need an accepted license)
import json
from pathlib import Path
from huggingface_hub import hf_hub_download
from detect.config import load_config
cfg = load_config(CONFIG)
raw = Path(cfg["paths"]["selfgen_raw"])
for name, g in cfg["selfgen"]["generators"].items():
    try:
        hf_hub_download(g["hf_id"], "config.json", token=os.environ.get("HF_TOKEN"))
        print(f"OK       {name:24s} {g['hf_id']}")
    except Exception as e:
        print(f"NO ACCESS {name:24s} {g['hf_id']}  ({type(e).__name__})")
"""),
    ("markdown", """
## 1. Timing run: 64 prompts per generator
Writes to separate `*_limit64` folders. Check the ETA before the full run.
"""),
    ("code", """
!python scripts/generate.py --config {CONFIG} --all --limit 64
"""),
    ("code", """
n = cfg["selfgen"]["n_prompts"]
total = 0
for name in cfg["selfgen"]["generators"]:
    r = json.loads((raw / f"{name}_limit64" / "timing.json").read_text())["runs"][-1]
    eta = r["seconds"] / r["texts"] * n / 60
    total += eta
    print(f"{name:24s} {r['seconds']/r['texts']:.2f} s/text -> ETA {eta:.0f} min for {n} texts")
print(f"Total generation ETA ~{total:.0f} min (+ ~10 min feature extraction)")
"""),
    ("markdown", "## 2. Full generation (resumable; re-run after a disconnect)"),
    ("code", """
!python scripts/generate.py --config {CONFIG} --all
"""),
    ("markdown", "## 3. Clean and filter (CPU) and look at samples"),
    ("code", """
!python scripts/build_selfgen.py --config {CONFIG}
from IPython.display import Markdown, display
display(Markdown(Path(cfg["paths"]["dataset"]).with_suffix(".samples.md").read_text()[:20000]))
"""),
    ("markdown", "## 4. Feature extraction for the new texts (resumable)"),
    ("code", """
!python scripts/extract.py --config {CONFIG}
"""),
    ("code", """
# GPU budget tracking (generation + extraction recorded on Drive for this phase)
def used(folder):
    p = Path(folder) / "timing.json"
    return sum(r["seconds"] for r in json.loads(p.read_text())["runs"]) if p.exists() else 0.0
gen = sum(used(d) for d in raw.iterdir() if d.is_dir())   # includes the timing runs
ext = used(Path(cfg["paths"]["features_dir"]) / cfg["scorer"]["name"])
print(f"Phase 2 GPU time: generation {gen/3600:.2f} h + extraction {ext/3600:.2f} h = {(gen+ext)/3600:.2f} h")
"""),
    ("markdown", """
Next, download to the laptop (same relative paths under `data/`):
`datasets/selfgen_v1.parquet` (+ `.report.json`, `.samples.md`) and the folder
`features_selfgen/qwen3-1.7b/`.
"""),
])

colab03 = nb([
    ("markdown", """
# 03 - Fine-tuned RoBERTa baseline (Phase 3) on a T4, resumable

Fine-tunes `roberta-base` once per fold (in-distribution + 7 held-out families) on the same
training splits as the hybrid detector and writes its scores for the calibration and test
texts to Drive. **If the session disconnects, run the setup cell and the full-run cell
again: finished folds are skipped.**

Needs: `GITHUB_TOKEN` in Colab Secrets and, on Drive, `MyDrive/ai-text-detect/datasets/`
with `raid_chat_midterm.parquet` and `selfgen_v1.parquet` (already there from Phases 1-2).
"""),
    ("code", """
!nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
"""),
    ("code", COLAB_SETUP.replace("__CONFIG__", "configs/phase3_roberta.yaml")),
    ("code", """
# Training / validation / scored texts per fold (no GPU needed)
!python scripts/train_roberta.py --config {CONFIG} --plan
"""),
    ("markdown", """
## 1. Timing run: in-distribution fold, 800 training texts, 1 epoch
Writes to a separate `roberta/_timing` folder. Check the ETA below before the full run.
"""),
    ("code", """
TIMING = os.environ["DATA_DIR"] + "/roberta/_timing"
!python scripts/train_roberta.py --config {CONFIG} --folds in_distribution --set roberta.max_train_texts=800 roberta.epochs=1 --out {TIMING}
"""),
    ("code", """
import json
from pathlib import Path
import pandas as pd
from detect.config import load_config
from detect.roberta import fold_plan
import importlib.util, sys
spec = importlib.util.spec_from_file_location("train_roberta", "scripts/train_roberta.py")
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)

cfg = load_config(CONFIG)
rc = cfg["roberta"]
m = json.loads(Path(TIMING, "scores", "in_distribution_seed0.json").read_text())
n_tr = sum(m["n_train"].values()); n_val = sum(m["n_val"].values())
n_ep = len(m["val_auroc_per_epoch"])
t_score = (m["score_seconds"] + m["val_seconds"]) / (m["n_scored"] + n_val * n_ep)  # s/text
t_train = (m["train_seconds"] - m["val_seconds"]) / (n_tr * n_ep)  # s per training text-epoch
data = pd.concat([pd.read_parquet(p) for p in cfg["paths"]["datasets"]], ignore_index=True)
total = 0.0
for f in tr.build_folds(data, cfg):
    p = fold_plan(data, f, rc, 0)
    total += (p["train"].sum() * rc["epochs"] * t_train
              + (p["val"].sum() * rc["epochs"] + p["score"].sum()) * t_score + 60)  # +load
n_seeds = len(rc.get("seeds", [0]))
print(f"{t_train*1000:.1f} ms per training text, {t_score*1000:.1f} ms per scored text")
print(f"ETA full run: {total/60:.0f} min per seed x {n_seeds} seed(s) = {total*n_seeds/3600:.2f} h")
"""),
    ("markdown", "## 2. Full run (resumable; re-run this cell after a disconnect)"),
    ("code", """
!python scripts/train_roberta.py --config {CONFIG}
"""),
    ("code", """
# GPU budget tracking for Phase 3 (timing run + full run)
total = 0.0
for d in Path(os.environ["DATA_DIR"], "roberta").glob("*"):
    p = d / "timing.json"
    if p.exists():
        s = sum(r["seconds"] for r in json.loads(p.read_text())["runs"])
        total += s
        print(f"{d.name}: {s/60:.1f} min")
print(f"Phase 3 GPU time: {total/3600:.2f} h")
for f in sorted(Path(cfg["paths"]["roberta_dir"], "scores").glob("*.json")):
    m = json.loads(f.read_text())
    print(f"{m['fold']:16s} seed {m['seed']}: best epoch {m['best_epoch']}, "
          f"val AUROC {', '.join(f'{a:.4f}' for a in m['val_auroc_per_epoch'])}")
"""),
    ("markdown", """
Next, download the folder `MyDrive/ai-text-detect/roberta/roberta-base/` to the laptop as
`data/roberta/roberta-base/` (it holds `manifest.json`, `timing.json`, `run_meta.json` and
`scores/`), then run `train_eval.py` and `report.py` with `--config configs/phase3_roberta.yaml`.
"""),
])

root = Path(__file__).resolve().parents[1] / "notebooks"
for name, obj in {"colab_01_data_and_generation.ipynb": colab01,
                  "colab_02_feature_extraction.ipynb": colab02,
                  "colab_03_roberta.ipynb": colab03,
                  "laptop_04_classify_and_report.ipynb": laptop04}.items():
    (root / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print("wrote", root / name)
