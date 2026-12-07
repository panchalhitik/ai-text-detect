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
CONFIG = "configs/midterm_raid_qwen3.yaml"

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
    ("code", COLAB_SETUP),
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

root = Path(__file__).resolve().parents[1] / "notebooks"
for name, obj in {"colab_02_feature_extraction.ipynb": colab02,
                  "laptop_04_classify_and_report.ipynb": laptop04}.items():
    (root / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print("wrote", root / name)
