"""Self-generated texts: prompt building, cleaning, dataset building, resumable generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from detect.config import load_config
from detect.data.selfgen import build_prompts, build_selfgen_dataset, clean_generation, is_refusal
from detect.data.splits import assign_group_splits
from detect.generate import generate_resumable, load_generations, load_generator

from test_splits import synthetic

ROOT = Path(__file__).resolve().parents[1]
SG = load_config(ROOT / "configs" / "phase2_selfgen.yaml")["selfgen"]


@pytest.mark.parametrize("raw,expected", [
    ("Sure, here's a news article:\n\nThe city council met today.", "The city council met today."),
    ("Here is the abstract for the paper titled \"X\":\nWe study graphs.", "We study graphs."),
    ("Title: Graph Things\nAbstract:\nWe study graphs.", "We study graphs."),
    ("**Title: Graph Things**\n\nWe study **dense** graphs.", "We study dense graphs."),
    ("# Big News\nThe city council met.\n## Details\nIt rained.", "The city council met.\nIt rained."),
    ("Graph Things\n\nWe study graphs.", "We study graphs."),             # repeated title
    ("<think>\n\n</think>\n\nThe council met.", "The council met."),
    ("Here we study graphs in detail.", "Here we study graphs in detail."),   # not a preamble
    ("**Graph Things**\n*A short subtitle here.*\nBody.", "A short subtitle here.\nBody."),
    ("Prices rose 2*3 times, a*b stays.", "Prices rose 2*3 times, a*b stays."),  # not italics
    # Cases taken from the Phase 2 timing-run samples (Gemma / Llama / Qwen)
    ("Here\u2019s an abstract for the paper \u201cGraph Things\u201d:\n\nAbstract\nWe study graphs.",
     "We study graphs."),                                                    # curly apostrophe
    ("Okay, here\u2019s the Reddit post text:\n\n---\n\n**Title: Graph Things**\n\nI need advice.",
     "I need advice."),
    ("Okay, so this is weird. I am 47 now and I remember it.\nMore text.",
     "Okay, so this is weird. I am 47 now and I remember it.\nMore text."),  # real opener, kept
    ("Sure! Here is the article.\nThe council met.", "The council met."),
    ("Certainly!\nThe council met.", "The council met."),
    ("Here's the thing.\nI moved out.", "Here's the thing.\nI moved out."),  # real opener, kept
    ("Okay, first years, let's be real. Here are some questions I have:\n* Time?",
     "Okay, first years, let's be real. Here are some questions I have:\n* Time?"),  # kept
    ("Okay, this post is long. Sorry!\nI moved out.", "Okay, this post is long. Sorry!\nI moved out."),
    ("The council met.\n---\nWould you like me to expand on any aspect of this article?",
     "The council met."),                                                    # chat outro
    ("It rained.\n---\nLet me know if you\u2019d like me to tweak this further!", "It rained."),
    ("It rained.\n---\n(Note: Please add replies below this text)", "It rained."),
    ("It rained.\n\nLet me know if you'd like me to adjust the tone!", "It rained."),
    ("It rained.\n---", "It rained."),
    ("Let me know what you think!", "Let me know what you think!"),         # real reddit ending
    ("See [the site](https://example.org/a) now.", "See the site now."),    # markdown link
    # Cases found in the full Phase 2 dataset (selfgen_v1, 4,497 texts)
    ("Reddit Post:\nTitle: Graph Things\nI need advice.", "I need advice."),
    ("* [Brewers Site](https://www.mlb.com/ Brewers)\n* Busch", "* Brewers Site\n* Busch"),
    ("Links:\n* [Wikipedia - Graph](https://en.wikipedia", "Links:\n* Wikipedia - Graph"),  # cut off
])
def test_clean_generation(raw, expected):
    assert clean_generation(raw, title="Graph Things") == expected


def test_clean_generation_title_with_quotes():
    title = "Anelka 'eyes Man City departure'"
    raw = "Anelka 'Eyes Man City Departure'\n\nThe striker spoke."
    assert clean_generation(raw, title=title) == "The striker spoke."
    raw = "**Anelka \u2018eyes Man City departure\u2019**\n\nThe striker spoke."
    assert clean_generation(raw, title=title) == "The striker spoke."


@pytest.mark.parametrize("text,expected", [
    ("I cannot write a post that compares self-harm to vaping. If you ...", True),
    ("I can’t help with that request.", True),
    ("I'm sorry, but I can't create content that promotes suicide.", True),
    ("I am unable to write this article.", True),
    ("I can't believe how hard this week was. I tried to write a post ...", False),
    ("I cannot stop thinking about my ex. Help me understand.", False),
    ("Getting rejected again. I can't write a cover letter that works.", False),
])
def test_is_refusal(text, expected):
    assert is_refusal(text) is expected


def _base():
    df = synthetic(400)
    df["title"] = "Title " + df["group_id"]
    df["text"] = df["text"] + " word" * 150
    return assign_group_splits(df, seed=0)


def test_build_prompts_matches_humans():
    base = _base()
    cfg = dict(SG, n_prompts=200)
    p = build_prompts(base, cfg)
    assert len(p) == 200 and p["prompt_id"].is_unique
    assert set(p["domain"].value_counts()) == {50}
    human = base[base.label == 0].set_index("uid")
    assert (p["split"].to_numpy() == human.loc[p["human_uid"], "split"].to_numpy()).all()
    assert (p["group_id"].to_numpy() == human.loc[p["human_uid"], "group_id"].to_numpy()).all()
    assert p["n_words"].between(cfg["min_words"], cfg["max_words"]).all()
    assert all('"Title g' in s for s in p["prompt"])
    assert p.equals(build_prompts(base, cfg))                      # deterministic


def test_build_selfgen_dataset(tiny_scorer):
    base = _base()
    p = build_prompts(base, dict(SG, n_prompts=40))
    words = " ".join(["model text news"] * 40)
    raw = pd.DataFrame({"model": "gemma-3-1b-it", "prompt_id": p["prompt_id"],
                        "generation": ["Sure, here it is:\n" + words + f" {i}" for i in range(40)],
                        "params": "{}"})
    raw.loc[0, "generation"] = "too short"
    raw.loc[1, "generation"] = raw.loc[2, "generation"]           # exact duplicate
    raw.loc[3, "generation"] = "I cannot write a post that glorifies self-harm. " + words
    rep = {}
    fams = load_config(ROOT / "configs" / "phase2_selfgen.yaml")["families"]
    df = build_selfgen_dataset(raw, p, fams, tiny_scorer["observer"], min_tokens=64,
                               max_tokens=256, report=rep)
    assert len(df) == 37 and rep["dropped_exact_duplicates"] == 1
    assert rep["dropped_refusals"] == {"gemma-3-1b-it": 1}
    assert not df["text"].str.startswith("I cannot").any()
    assert (df["family"] == "Gemma").all() and (df["label"] == 1).all()
    assert not df["text"].str.startswith("Sure").any()
    merged = df.merge(p, on="group_id", suffixes=("", "_p"))
    assert (merged["split"] == merged["split_p"]).all()


def _tiny_chat(tiny_scorer, tmp_path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny_scorer["performer"])
    tok.chat_template = ("{% for m in messages %}{{ m['content'] }}{% endfor %}"
                         "{% if add_generation_prompt %} the{% endif %}")
    d = tmp_path / "tiny_chat"
    tok.save_pretrained(d)
    from transformers import AutoModelForCausalLM
    AutoModelForCausalLM.from_pretrained(tiny_scorer["performer"]).save_pretrained(d)
    return {"hf_id": str(d), "dtype": "float32", "batch_size": 3}


def test_generation_is_resumable_and_reproducible(tiny_scorer, tmp_path):
    gcfg = _tiny_chat(tiny_scorer, tmp_path)
    prompts = pd.DataFrame({"prompt_id": [f"p{i}" for i in range(10)],
                            "prompt": ["a model writes " * (i % 4 + 1) for i in range(10)],
                            "domain": "news"})
    sampling = dict(t_min=0.7, t_max=1.0, top_p=0.95, max_new_tokens=8)
    loaded = load_generator(gcfg, device="cpu")
    out = generate_resumable(prompts, "tiny", gcfg, tmp_path / "gen", sampling, shard_size=4,
                             seed=1, device="cpu", loaded=loaded)
    g1 = load_generations(out).set_index("prompt_id").sort_index()
    assert len(g1) == 10 and set(g1.index) == set(prompts.prompt_id)
    temps = g1["params"].map(lambda s: __import__("json").loads(s)["temperature"])
    assert temps.between(0.7, 1.0).all()
    shards = sorted((out / "shards").glob("*.parquet"))
    assert len(shards) == 3
    shards[1].unlink()
    generate_resumable(prompts, "tiny", gcfg, out, sampling, shard_size=4, seed=1,
                       device="cpu", loaded=loaded)
    g2 = load_generations(out).set_index("prompt_id").sort_index()
    assert g2["generation"].equals(g1["generation"])                # same seeds -> same texts
    other = prompts.assign(prompt_id=prompts.prompt_id + "x")
    with pytest.raises(RuntimeError, match="different run"):
        generate_resumable(other, "tiny", gcfg, out, sampling, shard_size=4, seed=1,
                           device="cpu", loaded=loaded)


@pytest.mark.slow
def test_real_qwen3_chat_generation_without_thinking(tmp_path):
    """Qwen3-0.6B (instruct) on CPU: thinking disabled, cleaned output is plain text."""
    gcfg = {"hf_id": "Qwen/Qwen3-0.6B", "dtype": "float32", "batch_size": 2,
            "disable_thinking": True}
    prompts = pd.DataFrame({"prompt_id": ["a", "b"], "domain": ["news", "reddit"], "prompt": [
        SG["templates"]["news"].format(title="Local library extends opening hours", n=100),
        SG["templates"]["reddit"].format(title="My first marathon", n=100)]})
    out = generate_resumable(prompts, "qwen-dev", gcfg, tmp_path / "g",
                             dict(t_min=0.7, t_max=1.0, top_p=0.95, max_new_tokens=120),
                             shard_size=2, device="cpu")
    g = load_generations(out)
    titles = {"a": "Local library extends opening hours", "b": "My first marathon"}
    for pid, text in zip(g["prompt_id"], g["generation"]):
        assert "<think>" not in text and len(text.split()) > 30
        cleaned = clean_generation(text, titles[pid])
        first_line = cleaned.split("\n")[0].strip(" *#\"'").lower()
        assert "**" not in cleaned and first_line != titles[pid].lower()
        print("\n---\n", text[:300], "\n=> cleaned:\n", cleaned[:300])
