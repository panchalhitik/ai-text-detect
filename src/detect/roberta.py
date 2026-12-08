"""Fine-tuned roberta-base baseline on the same folds as the hybrid detector (Phase 3).

For every fold (in-distribution and each LOFO family) and seed:
  * training rows = the fold's training rows (same as the hybrid), minus 10% of the training
    *groups* held back as an in-family validation set, then subsampled to at most
    `max_train_texts`, stratified by generator (spec: at most about 8k texts per fold);
  * fine-tune for `epochs` epochs (AdamW, linear warm-up/decay, class-balanced loss, fp16 on GPU);
  * keep the epoch with the best validation AUROC (validation = training families only;
    the held-out family is never looked at);
  * score the fold's calibration and test rows: score = logit(AI) - logit(human).
The scores then go through exactly the same threshold procedure as every other detector
(`evaluate.run_experiment` with a detector of type `external`).

Outputs (resumable: a finished fold/seed is skipped):
  <out_dir>/manifest.json               settings + dataset fingerprint (refuses to mix runs)
  <out_dir>/scores/<fold>_seed<k>.parquet   uid, fold, seed, score
  <out_dir>/scores/<fold>_seed<k>.json      sizes, validation AUROC per epoch, chosen epoch, times
  <out_dir>/timing.json                 GPU time per fold, for budget tracking
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import environment_info, write_json_atomic

# Settings that change the scores; a mismatch with an existing manifest is an error.
MANIFEST_KEYS = ("model", "max_length", "epochs", "lr", "batch_size", "weight_decay",
                 "warmup_ratio", "max_grad_norm", "fp16", "max_train_texts", "val_fraction",
                 "class_weight")


# ---- Data selection (CPU, tested) -------------------------------------------------------

def split_validation(df: pd.DataFrame, train_mask: np.ndarray, frac: float,
                     seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold back a fraction of the training *groups* for validation (no group in both)."""
    groups = np.array(sorted(df.loc[train_mask, "group_id"].unique()))
    rng = np.random.default_rng(seed)
    n_val = int(round(frac * len(groups)))
    val_groups = set(rng.choice(groups, size=n_val, replace=False)) if n_val else set()
    in_val = df["group_id"].isin(val_groups).to_numpy()
    return train_mask & ~in_val, train_mask & in_val


def subsample_stratified(df: pd.DataFrame, mask: np.ndarray, max_texts: int | None,
                         seed: int) -> np.ndarray:
    """At most `max_texts` rows of `mask`, keeping each generator's share (humans count as
    one generator). Returns a boolean mask."""
    idx = np.flatnonzero(mask)
    if not max_texts or len(idx) <= max_texts:
        return mask.copy()
    rng = np.random.default_rng(seed)
    models = df["model"].to_numpy()[idx]
    frac = max_texts / len(idx)
    keep = []
    for m in sorted(set(models)):
        mi = idx[models == m]
        k = int(np.floor(len(mi) * frac))
        keep.append(rng.choice(mi, size=k, replace=False))
    keep = np.concatenate(keep)
    # rounding down leaves a few slots; fill them at random from the rest
    rest = np.setdiff1d(idx, keep)
    keep = np.concatenate([keep, rng.choice(rest, size=max_texts - len(keep), replace=False)])
    out = np.zeros(len(df), dtype=bool)
    out[keep] = True
    return out


def fold_plan(df: pd.DataFrame, fold, rcfg: dict, seed: int) -> dict:
    """Row masks for one fold and seed: train / val / scored."""
    tr, val = split_validation(df, fold.train, rcfg["val_fraction"], seed)
    tr = subsample_stratified(df, tr, rcfg.get("max_train_texts"), seed)
    return {"train": tr, "val": val, "score": fold.calib | fold.test}


def dataset_fingerprint(df: pd.DataFrame) -> str:
    d = df.sort_values("uid")
    h = hashlib.sha256()
    for row in zip(d["uid"], d["text"], d["label"], d["split"], d["family"]):
        h.update("\x1f".join(map(str, row)).encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()[:16]


# ---- Training and scoring (torch) ---------------------------------------------------------

def _length_batches(lengths: np.ndarray, batch_size: int) -> list[np.ndarray]:
    order = np.argsort(-lengths, kind="stable")       # similar lengths together: less padding
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def _score(model, tok, enc_ids: list[list[int]], batch_size: int, device, use_amp: bool):
    import torch
    lengths = np.array([len(x) for x in enc_ids])
    out = np.empty(len(enc_ids), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for b in _length_batches(lengths, batch_size):
            batch = tok.pad({"input_ids": [enc_ids[i] for i in b]}, return_tensors="pt").to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits.float()
            out[b] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return out


def _auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def train_and_score(df: pd.DataFrame, plan: dict, rcfg: dict, seed: int, device=None,
                    log=print) -> tuple[np.ndarray, dict]:
    """Fine-tune on plan['train'], select the epoch on plan['val'], score plan['score'] rows.
    Returns (scores for the plan['score'] rows in df order, info dict)."""
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(rcfg.get("fp16", True)) and device.type == "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(rcfg["model"])
    model = AutoModelForSequenceClassification.from_pretrained(rcfg["model"], num_labels=2)
    model.to(device)

    def enc(mask):
        return tok(df.loc[mask, "text"].tolist(), truncation=True,
                   max_length=rcfg["max_length"])["input_ids"]

    tr_ids, val_ids, sc_ids = enc(plan["train"]), enc(plan["val"]), enc(plan["score"])
    y_tr = df.loc[plan["train"], "label"].to_numpy().astype(int)
    y_val = df.loc[plan["val"], "label"].to_numpy().astype(int)

    # class-balanced loss (same idea as class_weight="balanced" for the logistic regression)
    if rcfg.get("class_weight", "balanced") == "balanced":
        counts = np.bincount(y_tr, minlength=2)
        w = torch.tensor(len(y_tr) / (2.0 * np.maximum(counts, 1)), dtype=torch.float32)
    else:
        w = torch.ones(2)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w.to(device))

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": rcfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=rcfg["lr"])
    bs, epochs = rcfg["batch_size"], rcfg["epochs"]
    steps = epochs * int(np.ceil(len(tr_ids) / bs))
    sched = get_linear_schedule_with_warmup(opt, int(rcfg["warmup_ratio"] * steps), steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    rng = np.random.default_rng(seed)
    val_auroc, best, best_state = [], -np.inf, None
    t0 = time.time()
    val_seconds = 0.0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_ids))
        total, n_seen = 0.0, 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            batch = tok.pad({"input_ids": [tr_ids[j] for j in b]}, return_tensors="pt").to(device)
            yb = torch.as_tensor(y_tr[b], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), rcfg["max_grad_norm"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach()) * len(b)
            n_seen += len(b)
        tv = time.time()
        auc = _auroc(y_val, _score(model, tok, val_ids, rcfg["eval_batch_size"], device, use_amp))
        val_seconds += time.time() - tv
        val_auroc.append(auc)
        log(f"  epoch {ep + 1}/{epochs}: train loss {total / max(n_seen, 1):.4f} | "
            f"val AUROC {auc:.4f} | {(time.time() - t0) / 60:.1f} min")
        if auc > best or best_state is None:
            best = auc
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            best_epoch = ep + 1
    train_seconds = time.time() - t0
    if best_epoch != epochs:
        model.load_state_dict(best_state)
    t1 = time.time()
    scores = _score(model, tok, sc_ids, rcfg["eval_batch_size"], device, use_amp)
    info = {"val_auroc_per_epoch": val_auroc, "best_epoch": best_epoch,
            "train_seconds": round(train_seconds, 1),          # training + validation
            "val_seconds": round(val_seconds, 1),              # validation scoring only
            "score_seconds": round(time.time() - t1, 1),
            "device": device.type, "fp16": use_amp}
    del model, best_state, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores, info


# ---- Driver: folds x seeds, resumable --------------------------------------------------

def _counts(df, mask) -> dict:
    return {str(k): int(v) for k, v in df.loc[mask, "model"].value_counts().sort_index().items()}


def run_roberta(df: pd.DataFrame, folds: list, rcfg: dict, out_dir, seeds=(0,),
                device=None, log=print) -> list[Path]:
    """Train/score every fold x seed that is not done yet. `folds` are Fold objects."""
    out_dir = Path(out_dir)
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    manifest = {**{k: rcfg.get(k) for k in MANIFEST_KEYS},
                "dataset_fingerprint": dataset_fingerprint(df), "n_texts": len(df)}
    mpath = out_dir / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), v) for k, v in manifest.items() if old.get(k) != v}
        if diff:
            raise RuntimeError(f"{out_dir} holds RoBERTa scores from a different run {diff}. "
                               "Use another output directory or delete it.")
    else:
        write_json_atomic(mpath, {**manifest, "environment": environment_info()})

    written = []
    for fold in folds:
        for seed in seeds:
            stem = out_dir / "scores" / f"{fold.name}_seed{seed}"
            if stem.with_suffix(".parquet").exists():
                log(f"[roberta] {fold.name} seed {seed}: done, skipped")
                continue
            plan = fold_plan(df, fold, rcfg, seed)
            log(f"[roberta] {fold.name} seed {seed}: train {int(plan['train'].sum())} | "
                f"val {int(plan['val'].sum())} | score {int(plan['score'].sum())}")
            scores, info = train_and_score(df, plan, rcfg, seed, device=device, log=log)
            res = pd.DataFrame({"uid": df.loc[plan["score"], "uid"].to_numpy(),
                                "fold": fold.name, "seed": seed, "score": scores})
            if not np.isfinite(res["score"]).all():
                raise ValueError(f"Non-finite RoBERTa scores on {fold.name}")
            meta = {"fold": fold.name, "held_out": fold.held_out, "seed": seed, **info,
                    "n_train": _counts(df, plan["train"]), "n_val": _counts(df, plan["val"]),
                    "n_scored": int(plan["score"].sum())}
            tmp = stem.with_suffix(".parquet.tmp")
            res.to_parquet(tmp, index=False)
            write_json_atomic(stem.with_suffix(".json"), meta)
            tmp.replace(stem.with_suffix(".parquet"))     # parquet last = fold finished
            tpath = out_dir / "timing.json"
            timing = json.loads(tpath.read_text()) if tpath.exists() else {"runs": []}
            timing["runs"].append({"fold": fold.name, "seed": seed, "device": info["device"],
                                   "seconds": info["train_seconds"] + info["score_seconds"],
                                   "n_train": int(plan["train"].sum()),
                                   "n_scored": int(plan["score"].sum())})
            write_json_atomic(tpath, timing)
            log(f"[roberta] {fold.name} seed {seed}: best epoch {info['best_epoch']}, "
                f"{(info['train_seconds'] + info['score_seconds']) / 60:.1f} min")
            written.append(stem.with_suffix(".parquet"))
    return written


def load_scores(scores_dir) -> pd.DataFrame:
    """All finished fold/seed score files of a run (uid, fold, seed, score)."""
    files = sorted((Path(scores_dir) / "scores").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No RoBERTa score files in {scores_dir}/scores")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
