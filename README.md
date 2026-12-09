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

## Reproduce the midterm results

1. **Laptop:** build the RAID subset (downloads RAID `train_none.csv`, ~800 MB, once):
   ```powershell
   .venv\Scripts\python scripts\prepare_data.py --config configs\midterm_raid_qwen3.yaml --inventory
   .venv\Scripts\python scripts\prepare_data.py --config configs\midterm_raid_qwen3.yaml
   ```
   Copy `data/datasets/raid_chat_midterm.parquet` to `MyDrive/ai-text-detect/datasets/`.
2. **Colab (T4):** run `notebooks/colab_02_feature_extraction.ipynb` (timing run on 200
   texts, then the full run; re-run after a disconnect to resume).
3. **Laptop:** copy `MyDrive/ai-text-detect/features/qwen3-1.7b/` to `data/features/qwen3-1.7b/`, then
   ```powershell
   .venv\Scripts\python scripts\train_eval.py --config configs\midterm_raid_qwen3.yaml
   .venv\Scripts\python scripts\report.py --config configs\midterm_raid_qwen3.yaml
   ```
   or run `notebooks/laptop_04_classify_and_report.ipynb`.

## Phase 2: self-generated texts

`configs/phase2_selfgen.yaml` adds Llama-3.2-3B-Instruct, Qwen3-4B and Gemma-3-1B-IT
(families Llama, Qwen, Gemma). Prompts come from the titles of 1,500 human texts of the
RAID subset; each generated text joins its human text's group and split. Qwen3-4B is used
instead of Qwen3-1.7B because Qwen3-1.7B is the scorer's performer.

1. **Colab (T4):** `notebooks/colab_01_data_and_generation.ipynb` (timing run, resumable
   generation, cleaning, feature extraction). Needs `HF_TOKEN` with access to the gated
   Llama and Gemma repos.
2. **Laptop:** copy `datasets/selfgen_v1.parquet` and `features_selfgen/qwen3-1.7b/` from
   Drive into `data/`, then run `train_eval.py` and `report.py` with
   `--config configs/phase2_selfgen.yaml`.

## Phase 3: fine-tuned RoBERTa baseline

`configs/phase3_roberta.yaml` fine-tunes `roberta-base` (256 tokens, fp16, lr 2e-5, up to
2 epochs with the epoch chosen on in-family validation, at most 8,000 training texts per
fold) on the same folds as the hybrid. Its scores go through the same threshold rule as a
detector of type `external`.

1. **Colab (T4):** `notebooks/colab_03_roberta.ipynb` (plan, timing run, resumable full
   run). Writes `MyDrive/ai-text-detect/roberta/roberta-base/scores/`.
2. **Laptop:** copy that folder to `data/roberta/roberta-base/`, then run `train_eval.py`
   and `report.py` with `--config configs/phase3_roberta.yaml`.

The config also evaluates RoBERTa seed 1 and a character n-gram TF-IDF classifier
(`type: ngram`) as diagnostics. Results and discussion: [`results/PHASE3.md`](results/PHASE3.md).

`configs/dev_dryrun_qwen3_0.6b.yaml` runs the same pipeline on CPU with the small
Qwen3-0.6B pair (`scripts/extract.py ... --limit 600`) to check everything end to end;
its outputs stay under `DATA_DIR` and are not results.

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
