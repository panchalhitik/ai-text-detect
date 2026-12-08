"""Resumable batched text generation with chat models (GPU).

Writes raw generations in Parquet shards (default 200 texts each) and skips shards that
already exist, so a disconnected Colab session continues where it stopped. Cleaning and
filtering happen later in `detect.data.selfgen.build_selfgen_dataset`.

Sampling: top_p = 0.95, temperature drawn uniformly from [t_min, t_max] per batch, with a
seed derived from (seed, shard, batch) so a resumed run reproduces the same settings.
All settings are recorded per text in the `params` column.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data.selfgen import params_json
from .utils import Progress, environment_info, write_json_atomic


def load_generator(gcfg: dict, device: str = "auto"):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    token = os.environ.get("HF_TOKEN")
    dtype_name = gcfg.get("dtype", "float16")
    if device == "cpu":
        dtype_name = "float32"
    tok = AutoTokenizer.from_pretrained(gcfg["hf_id"], token=token)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"token": token, "attn_implementation": gcfg.get("attn_implementation", "sdpa")}
    major_minor = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    kw["dtype" if major_minor >= (4, 56) else "torch_dtype"] = getattr(torch, dtype_name)
    model = AutoModelForCausalLM.from_pretrained(gcfg["hf_id"], **kw).to(device).eval()
    return tok, model, device, dtype_name


def render_prompt(tok, prompt: str, gcfg: dict) -> str:
    kw = {}
    if gcfg.get("disable_thinking"):          # Qwen3: no <think> block
        kw["enable_thinking"] = False
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, **kw)


def _fingerprint(ids) -> str:
    h = hashlib.sha256()
    for x in ids:
        h.update(str(x).encode())
    return h.hexdigest()[:16]


def generate_resumable(prompts: pd.DataFrame, name: str, gcfg: dict, out_dir: str | os.PathLike,
                       sampling: dict, shard_size: int = 200, limit: int | None = None,
                       seed: int = 0, device: str = "auto", loaded=None) -> Path:
    """Generate one text per prompt with generator `name` (config key), resumably."""
    out_dir = Path(out_dir)
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    prompts = prompts.sort_values("prompt_id").reset_index(drop=True)
    if limit is not None:
        prompts = prompts.sample(n=min(limit, len(prompts)), random_state=0).reset_index(drop=True)

    tok, model, device, dtype_name = loaded or load_generator(gcfg, device)
    chats = [render_prompt(tok, p, gcfg) for p in prompts["prompt"]]
    enc = tok(chats, add_special_tokens=False)["input_ids"]   # templates already add BOS
    lens = np.array([len(e) for e in enc])
    order = np.lexsort((prompts["prompt_id"].to_numpy(), -lens))   # longest prompts first

    max_new = int(sampling["max_new_tokens"])
    manifest = {"generator": name, "hf_id": gcfg["hf_id"], "dtype": dtype_name,
                "shard_size": shard_size, "max_new_tokens": max_new,
                "temperature_range": [sampling["t_min"], sampling["t_max"]],
                "top_p": sampling["top_p"], "seed": seed, "n_prompts": len(prompts),
                "prompts_fingerprint": _fingerprint(prompts["prompt_id"].to_numpy()[order])}
    mpath = out_dir / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), v) for k, v in manifest.items() if old.get(k) != v}
        if diff:
            raise RuntimeError(f"{out_dir} holds generations from a different run {diff}")
    else:
        write_json_atomic(mpath, {**manifest, "environment": environment_info()})

    bs = int(gcfg.get("batch_size", 16))
    n_shards = (len(prompts) + shard_size - 1) // shard_size
    todo = [i for i in range(n_shards) if not (shard_dir / f"shard_{i:05d}.parquet").exists()]
    n_todo = sum(min(shard_size, len(prompts) - i * shard_size) for i in todo)
    print(f"[generate:{name}] {len(prompts)} prompts, {n_shards} shards, "
          f"{n_shards - len(todo)} done, device={device}, dtype={dtype_name}, batch={bs}",
          flush=True)
    prog = Progress(n_todo, desc=f"generate:{name}")
    eos_ids = model.generation_config.eos_token_id
    eos_ids = {e for e in (eos_ids if isinstance(eos_ids, list) else [eos_ids]) if e is not None}
    if tok.eos_token_id is not None:
        eos_ids.add(tok.eos_token_id)

    for i in todo:
        sel = order[i * shard_size:(i + 1) * shard_size]
        rows = []
        for b in range(0, len(sel), bs):
            idx = sel[b:b + bs]
            bseed = seed * 1_000_003 + i * 1009 + b
            temp = float(np.random.default_rng(bseed).uniform(sampling["t_min"], sampling["t_max"]))
            torch.manual_seed(bseed)
            L = int(lens[idx].max())
            inp = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):                      # left padding
                inp[r, L - lens[j]:] = torch.tensor(enc[j])
                att[r, L - lens[j]:] = 1
            with torch.inference_mode():
                out = model.generate(input_ids=inp.to(device), attention_mask=att.to(device),
                                     do_sample=True, temperature=temp,
                                     top_p=float(sampling["top_p"]), top_k=0,
                                     max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
            new = out[:, L:].cpu()
            for r, j in enumerate(idx):
                toks = new[r].tolist()
                finished = any(t in eos_ids for t in toks)
                n_new = next((k for k, t in enumerate(toks) if t in eos_ids), len(toks))
                rows.append({
                    "model": name, "prompt_id": prompts["prompt_id"].iat[j],
                    "generation": tok.decode(toks[:n_new], skip_special_tokens=True),
                    "n_new_tokens": n_new, "finished": finished,
                    "params": params_json(hf_id=gcfg["hf_id"], temperature=round(temp, 4),
                                          top_p=sampling["top_p"], top_k=0,
                                          max_new_tokens=max_new, dtype=dtype_name,
                                          seed=bseed, template_domain=prompts["domain"].iat[j]),
                })
            prog.update(len(idx))
        tmp = shard_dir / f"shard_{i:05d}.parquet.tmp"
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        os.replace(tmp, shard_dir / f"shard_{i:05d}.parquet")
    prog.update(0, force=True)
    tpath = out_dir / "timing.json"
    timing = json.loads(tpath.read_text()) if tpath.exists() else {"runs": []}
    timing["runs"].append({"texts": n_todo, "seconds": round(prog.elapsed_s, 1),
                           "device": device, "batch_size": bs})
    write_json_atomic(tpath, timing)
    return out_dir


def load_generations(out_dir: str | os.PathLike) -> pd.DataFrame:
    files = sorted((Path(out_dir) / "shards").glob("shard_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No generation shards in {out_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
