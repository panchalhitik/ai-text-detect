# Hybrid detection of AI-generated text

MA-INF 4240 "Hybrid Learning and Applications", Uni Bonn.

A **frozen** small LLM pair (observer + performer) reads each text and produces
per-token surprise statistics. Five features (mean log-prob, mean log-rank, mean
entropy, burstiness, Binoculars ratio) feed a **classical classifier** trained on
CPU. Every detector's threshold is the 99th percentile of its scores on held-out
**human** calibration texts, so about 1% of humans are flagged. Main protocol:
leave-one-family-out (LOFO). Main metric: TPR at 1% FPR.

## Layout

```
configs/            one YAML per experiment (+ scorers/*.yaml, merged via _base_)
src/detect/
  config.py         YAML + ${ENV} interpolation (DATA_DIR defaults to ./data)
  data/schema.py    common schema every data source must output
  data/clean.py     whitespace normalization (same for both classes)
  data/splits.py    group-aware 60/20/20 split, in-distribution and LOFO folds
  features.py       per-token stats, 5 features, Binoculars, Fast-DetectGPT, resumable shards
  classify.py       threshold calibration, logistic regression, group-aware tuning
  evaluate.py       TPR at threshold, actual FPR, AUROC, TPR@FPR from ROC, bootstrap CIs
scripts/            thin CLI entry points
tests/              pytest (fast tests run by default; `-m slow` downloads real models)
results/            generated tables and figures only
```

## Setup (laptop)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

`requirements-lock.txt` lists the exact versions used locally. Every result folder
also contains a `run_meta.json` with the resolved config and library versions.

## Data location

All data lives under `DATA_DIR` (environment variable): Google Drive on Colab,
`/kaggle/working` on Kaggle, `./data` locally. Nothing under it goes into git.

## Conventions

* Logits at position t predict token t+1; texts are truncated to the first 256
  scorer tokens; texts under 64 tokens are dropped.
* Zero-shot scores are oriented so that higher = more AI-like.
* Binoculars uses the paper's Eq. (4) (observer log-PPL / cross-PPL). The official
  code puts the performer in the numerator; that variant is available as
  `binoculars_code_score`.
* Per-token arrays are cached as float32 by default (float16 shifts Fast-DetectGPT by
  ~1e-2; see `features.py`).
