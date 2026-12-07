"""Foundation-model part: per-token surprise statistics, the 5 features and the zero-shot scores.

One forward pass of a frozen *observer* and a frozen *performer* model per text
(they must share a tokenizer). Logits at position t predict token t+1. Per
predicted position t we compute, in float32 on the device:

  logp_obs      log p_obs(x_{t+1} | x_<=t)                  (observer log-prob of the actual token)
  logp_perf     log p_perf(x_{t+1} | x_<=t)                 (performer log-prob; Binoculars code variant)
  logrank_obs   log rank of x_{t+1} under the observer        (rank 1 = top guess; ties count in our favour)
  entropy_obs   H(p_obs(. | x_<=t))
  xent_obs_perf -sum_v p_obs(v) log p_perf(v)               (Binoculars cross-perplexity term)
  fdg_mu        sum_v p_perf(v) log p_obs(v)                (Fast-DetectGPT analytic mean)
  fdg_var       sum_v p_perf(v) log^2 p_obs(v) - fdg_mu^2   (Fast-DetectGPT analytic variance)

These arrays (up to max_tokens-1 positions) are cached in Parquet shards so every
aggregation (features, prefixes for the length experiment) runs on CPU. The cache
dtype defaults to float32: with float16, Fast-DetectGPT recomputed from the cache
drifts by ~1e-2 (its numerator is a difference of two large, similar sums), and
float32 costs only ~7 KB per text.

References for the zero-shot scores (checked against the papers and official code):

* Binoculars - Hans et al., "Spotting LLMs With Binoculars", ICML 2024, arXiv:2401.12070.
    Eq. (2): log PPL_M(s)        = -(1/L) sum_i log Y_{i, x_i}
    Eq. (3): log X-PPL_{M1,M2}(s) = -(1/L) sum_i M1(s)_i . log(M2(s)_i)
    Eq. (4): B_{M1,M2}(s)         = log PPL_M1(s) / log X-PPL_{M1,M2}(s)
  with M1 = observer, M2 = performer. Lower B = more machine-like.
  NOTE: the official code (ahans30/Binoculars, binoculars/detector.py) computes the
  numerator with the *performer* logits (`ppl = perplexity(encodings, performer_logits)`),
  while x_ppl = entropy(observer_logits, performer_logits) matches Eq. (3). We use the
  paper's Eq. (4) (`binoculars`) and also provide the code variant (`binoculars_code`).

* Fast-DetectGPT - Bao et al., "Fast-DetectGPT: Efficient Zero-Shot Detection of
  Machine-Generated Text via Conditional Probability Curvature", ICLR 2024, arXiv:2310.05130.
    Eq. (3): d(x, p_theta, q_phi) = (log p_theta(x|x) - mu~) / sigma~
    App. B, Eq. (6): mu~ = sum_j sum_v q_phi(v|x_<j) log p_theta(v|x_<j)
    App. B, Eq. (7): sigma~^2 = sum_j ( sum_v q_phi(v|x_<j) log^2 p_theta(v|x_<j) - mu~_j^2 )
  p_theta = scoring model, q_phi = sampling/reference model. As in the official
  `get_sampling_discrepancy_analytic` (baoguangsheng/fast-detect-gpt,
  scripts/fast_detect_gpt.py), the reference model's probabilities weight the scoring
  model's log-probs. Here: scoring = observer, reference = performer.
  Higher d = more machine-like.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .utils import Progress, environment_info, write_json_atomic

TOKEN_ARRAYS = (
    "logp_obs", "logp_perf", "logrank_obs", "entropy_obs",
    "xent_obs_perf", "fdg_mu", "fdg_var",
)
CORE_FEATURES = ("mean_logp", "mean_logrank", "mean_entropy", "burstiness", "binoculars")
# Zero-shot detector scores, oriented so that higher = more AI-like.
ZERO_SHOT_SCORES = ("binoculars_score", "binoculars_code_score", "fast_detectgpt")


# --------------------------------------------------------------------------------------
# Per-token statistics from logits (pure torch, used on GPU and in tests)
# --------------------------------------------------------------------------------------

@torch.inference_mode()
def token_stats(obs_logits: torch.Tensor, perf_logits: torch.Tensor, input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None, chunk: int = 4
                ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Per-position statistics for a batch.

    Args:
        obs_logits, perf_logits: [B, T, V] logits of observer and performer.
        input_ids: [B, T] token ids. attention_mask: [B, T] (1 = real token).
        chunk: rows processed at a time in float32, to bound GPU memory.
    Returns:
        (stats, valid): stats[name] is a float32 [B, T-1] tensor for each name in
        TOKEN_ARRAYS; valid is a bool [B, T-1] mask of real predicted positions.
    """
    if obs_logits.shape != perf_logits.shape:
        raise ValueError(f"Observer/performer logits differ in shape: "
                         f"{tuple(obs_logits.shape)} vs {tuple(perf_logits.shape)}")
    B, T, _ = obs_logits.shape
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    labels = input_ids[:, 1:]
    valid = (attention_mask[:, 1:] > 0) & (attention_mask[:, :-1] > 0)

    out = {k: torch.empty(B, T - 1, dtype=torch.float32, device=obs_logits.device)
           for k in TOKEN_ARRAYS}
    for s in range(0, B, chunk):
        e = min(s + chunk, B)
        lp_o = torch.log_softmax(obs_logits[s:e, :-1].float(), dim=-1)
        lp_p = torch.log_softmax(perf_logits[s:e, :-1].float(), dim=-1)
        y = labels[s:e].unsqueeze(-1)
        logp_o = lp_o.gather(-1, y).squeeze(-1)
        out["logp_obs"][s:e] = logp_o
        out["logp_perf"][s:e] = lp_p.gather(-1, y).squeeze(-1)
        out["logrank_obs"][s:e] = torch.log(
            (lp_o > logp_o.unsqueeze(-1)).sum(-1).float() + 1.0)
        p_o = lp_o.exp()
        out["entropy_obs"][s:e] = -(p_o * lp_o).sum(-1)
        out["xent_obs_perf"][s:e] = -(p_o * lp_p).sum(-1)
        del p_o
        p_p = lp_p.exp()
        mu = (p_p * lp_o).sum(-1)
        out["fdg_mu"][s:e] = mu
        out["fdg_var"][s:e] = (p_p * lp_o.square()).sum(-1) - mu.square()
        del lp_o, lp_p, p_p
    return out, valid


# --------------------------------------------------------------------------------------
# Aggregation: per-token arrays -> features and zero-shot scores (numpy, CPU)
# --------------------------------------------------------------------------------------

def aggregate(arrays: dict[str, np.ndarray], max_positions: int | None = None) -> dict[str, float]:
    """Compute the 5 core features and zero-shot scores for one text.

    arrays: 1-D per-position arrays (any float dtype) for each name in TOKEN_ARRAYS.
    max_positions: use only the first k predicted positions (prefix experiments).
    """
    a = {k: np.asarray(arrays[k], dtype=np.float64)[:max_positions] for k in TOKEN_ARRAYS}
    n = len(a["logp_obs"])
    if n == 0:
        return {k: float("nan") for k in (*CORE_FEATURES, *ZERO_SHOT_SCORES)} | {"n_positions": 0}
    nll = -a["logp_obs"]
    mean_xent = a["xent_obs_perf"].mean()
    binoculars = nll.mean() / mean_xent                       # Eq. (4), observer numerator
    binoculars_code = (-a["logp_perf"]).mean() / mean_xent    # official-code numerator
    var_sum = a["fdg_var"].sum()
    fdg = (a["logp_obs"].sum() - a["fdg_mu"].sum()) / np.sqrt(var_sum) if var_sum > 0 else np.nan
    return {
        "mean_logp": a["logp_obs"].mean(),
        "mean_logrank": a["logrank_obs"].mean(),
        "mean_entropy": a["entropy_obs"].mean(),
        "burstiness": nll.std(),          # population std (ddof=0) of the surprise -log p
        "binoculars": binoculars,
        "binoculars_score": -binoculars,  # higher = more AI-like
        "binoculars_code_score": -binoculars_code,
        "fast_detectgpt": fdg,            # higher = more AI-like
        "n_positions": n,
    }


def features_from_tokens(tok_df: pd.DataFrame, max_positions: int | None = None) -> pd.DataFrame:
    """Aggregate a table of cached per-token arrays (one row per text) into features."""
    rows = []
    for rec in tok_df[["uid", *TOKEN_ARRAYS]].itertuples(index=False):
        d = rec._asdict()
        feats = aggregate({k: d[k] for k in TOKEN_ARRAYS}, max_positions)
        rows.append({"uid": d["uid"], **feats})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------

def assert_same_tokenizer(tok_a, tok_b) -> None:
    """Binoculars and Fast-DetectGPT compare distributions token by token: vocabularies must match."""
    if tok_a.get_vocab() != tok_b.get_vocab():
        raise ValueError("Observer and performer tokenizers have different vocabularies")


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _load_model(name: str, dtype: torch.dtype, device: str, attn: str | None, token: str | None):
    import transformers
    from transformers import AutoModelForCausalLM
    kwargs = {"token": token}
    if attn:
        kwargs["attn_implementation"] = attn
    major_minor = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    kwargs["dtype" if major_minor >= (4, 56) else "torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    return model.to(device).eval()


def load_scorer(scorer_cfg: dict, device: str = "auto"):
    """Load tokenizer, observer and performer from a scorer config section.

    scorer_cfg keys: name, observer, performer, dtype (float16|float32|bfloat16),
    attn_implementation (default "sdpa").
    """
    from transformers import AutoTokenizer
    device = _resolve_device(device)
    token = os.environ.get("HF_TOKEN")  # read from env only; never logged
    dtype_name = scorer_cfg.get("dtype", "float16")
    if device == "cpu" and dtype_name != "float32":
        print(f"[load_scorer] CPU run: using float32 instead of {dtype_name}")
        dtype_name = "float32"
    dtype = getattr(torch, dtype_name)
    attn = scorer_cfg.get("attn_implementation", "sdpa")
    tok = AutoTokenizer.from_pretrained(scorer_cfg["observer"], token=token)
    tok_p = AutoTokenizer.from_pretrained(scorer_cfg["performer"], token=token)
    assert_same_tokenizer(tok, tok_p)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    observer = _load_model(scorer_cfg["observer"], dtype, device, attn, token)
    performer = _load_model(scorer_cfg["performer"], dtype, device, attn, token)
    if observer.config.vocab_size != performer.config.vocab_size:
        raise ValueError("Observer and performer have different vocab sizes")
    return tok, observer, performer, device, dtype_name


# --------------------------------------------------------------------------------------
# Resumable extraction
# --------------------------------------------------------------------------------------

def _dataset_fingerprint(uids: Iterable[str], texts: Iterable[str]) -> str:
    h = hashlib.sha256()
    for u, t in zip(uids, texts):
        h.update(u.encode())
        h.update(hashlib.sha256(t.encode()).digest())
    return h.hexdigest()[:16]


def tokenize_texts(tok, texts: list[str], max_tokens: int) -> list[list[int]]:
    enc = tok(texts, truncation=True, max_length=max_tokens, add_special_tokens=True)
    return enc["input_ids"]


def _write_shard(path: Path, uids: list[str], n_tokens: list[int],
                 arrays: dict[str, list[np.ndarray]], summary: list[dict],
                 cache_dtype: str = "float32") -> None:
    cols: dict[str, pa.Array] = {
        "uid": pa.array(uids, type=pa.string()),
        "n_tokens": pa.array(n_tokens, type=pa.int32()),
    }
    for k in TOKEN_ARRAYS:
        np_t, pa_t = {"float16": (np.float16, pa.float16()),
                      "float32": (np.float32, pa.float32())}[cache_dtype]
        cols[k] = pa.array([a.astype(np_t) for a in arrays[k]], type=pa.list_(pa_t))
    # float32 summaries computed on the device before any down-casting
    for k in (*CORE_FEATURES, *ZERO_SHOT_SCORES):
        cols[f"f32_{k}"] = pa.array([s[k] for s in summary], type=pa.float32())
    table = pa.table(cols)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def extract_features(df: pd.DataFrame, scorer_cfg: dict, out_dir: str | os.PathLike,
                     max_tokens: int = 256, batch_size: int = 16, shard_size: int = 512,
                     stat_chunk: int = 4, device: str = "auto", limit: int | None = None,
                     models=None, cache_dtype: str = "float32") -> Path:
    """Run observer+performer over df['text'] and write per-token arrays in Parquet shards.

    Resumable: shards that already exist are skipped. The shard plan (text order) is
    fixed by the manifest, so re-running after a disconnect continues where it stopped.
    `models` = (tok, observer, performer, device, dtype_name) to reuse loaded models.
    """
    out_dir = Path(out_dir)
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    if limit is not None:
        df = df.sample(n=min(limit, len(df)), random_state=0).reset_index(drop=True)

    tok, observer, performer, device, dtype_name = models or load_scorer(scorer_cfg, device)

    ids = tokenize_texts(tok, df["text"].tolist(), max_tokens)
    n_tok = np.array([len(x) for x in ids])
    # Longest first: an out-of-memory batch shows up immediately, not after an hour.
    order = np.lexsort((df["uid"].to_numpy(), -n_tok))
    uids_sorted = df["uid"].to_numpy()[order].tolist()

    manifest = {
        "scorer": scorer_cfg.get("name"),
        "observer": scorer_cfg["observer"],
        "performer": scorer_cfg["performer"],
        "dtype": dtype_name,
        "max_tokens": max_tokens,
        "shard_size": shard_size,
        "n_texts": len(df),
        "dataset_fingerprint": _dataset_fingerprint(uids_sorted, df["text"].to_numpy()[order]),
        "token_arrays": list(TOKEN_ARRAYS),
        "cache_dtype": cache_dtype,
    }
    mpath = out_dir / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        keys = ("observer", "performer", "max_tokens", "shard_size", "dataset_fingerprint", "dtype",
                "cache_dtype")
        diff = {k: (old.get(k), manifest[k]) for k in keys if old.get(k) != manifest[k]}
        if diff:
            raise RuntimeError(f"{out_dir} holds shards from a different run {diff}. "
                               "Use another output directory or delete it.")
    else:
        write_json_atomic(mpath, {**manifest, "environment": environment_info()})

    n_shards = (len(df) + shard_size - 1) // shard_size
    todo = [i for i in range(n_shards) if not (shard_dir / f"shard_{i:05d}.parquet").exists()]
    print(f"[extract] {len(df)} texts, {n_shards} shards, {n_shards - len(todo)} already done, "
          f"device={device}, dtype={dtype_name}", flush=True)
    n_todo_texts = sum(min(shard_size, len(df) - i * shard_size) for i in todo)
    prog = Progress(n_todo_texts, desc="extract")
    pad_id = tok.pad_token_id

    for i in todo:
        sel = order[i * shard_size:(i + 1) * shard_size]
        s_uids, s_ntok = [], []
        s_arrays: dict[str, list[np.ndarray]] = {k: [] for k in TOKEN_ARRAYS}
        s_summary: list[dict] = []
        for b in range(0, len(sel), batch_size):
            rows = sel[b:b + batch_size]
            L = int(n_tok[rows].max())
            inp = torch.full((len(rows), L), pad_id, dtype=torch.long)
            att = torch.zeros((len(rows), L), dtype=torch.long)
            for r, row in enumerate(rows):
                seq = ids[row]
                inp[r, :len(seq)] = torch.tensor(seq)
                att[r, :len(seq)] = 1
            inp, att = inp.to(device), att.to(device)
            with torch.inference_mode():
                lo = observer(input_ids=inp, attention_mask=att).logits
                lp = performer(input_ids=inp, attention_mask=att).logits
                stats, valid = token_stats(lo, lp, inp, att, chunk=stat_chunk)
                del lo, lp
            stats = {k: v.cpu().numpy() for k, v in stats.items()}
            valid = valid.cpu().numpy()
            for r, row in enumerate(rows):
                m = valid[r]
                arr = {k: stats[k][r][m] for k in TOKEN_ARRAYS}
                bad = [k for k in TOKEN_ARRAYS if not np.isfinite(arr[k]).all()]
                if bad:
                    raise FloatingPointError(
                        f"Non-finite {bad} for uid={df['uid'].iat[row]} with dtype={dtype_name}. "
                        "Set scorer.dtype: float32 in the config for this model pair.")
                s_uids.append(str(df["uid"].iat[row]))
                s_ntok.append(int(n_tok[row]))
                for k in TOKEN_ARRAYS:
                    s_arrays[k].append(arr[k])
                s_summary.append(aggregate(arr))
            prog.update(len(rows))
        _write_shard(shard_dir / f"shard_{i:05d}.parquet", s_uids, s_ntok, s_arrays, s_summary,
                     cache_dtype)
    prog.update(0, force=True)
    timing_path = out_dir / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"runs": []}
    timing["runs"].append({"texts": n_todo_texts, "seconds": round(prog.elapsed_s, 1),
                           "device": device, "batch_size": batch_size})
    write_json_atomic(timing_path, timing)
    return out_dir


def load_token_arrays(out_dir: str | os.PathLike) -> pd.DataFrame:
    """Read all shards of one extraction run into one DataFrame (one row per text)."""
    shard_dir = Path(out_dir) / "shards"
    files = sorted(shard_dir.glob("shard_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No shards in {shard_dir}")
    tables = [pq.read_table(f) for f in files]
    df = pa.concat_tables(tables).to_pandas()
    for k in TOKEN_ARRAYS:
        df[k] = df[k].map(lambda x: np.asarray(x, dtype=np.float32))
    return df
