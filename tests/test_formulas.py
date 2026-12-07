"""Per-token statistics and the zero-shot formulas, checked against direct reimplementations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from detect.features import TOKEN_ARRAYS, aggregate, token_stats


def _random_batch(B=3, T=12, V=50, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    lo = torch.randn(B, T, V, generator=g) * scale
    lp = torch.randn(B, T, V, generator=g) * scale
    ids = torch.randint(0, V, (B, T), generator=g)
    return lo, lp, ids


# ---- Official Fast-DetectGPT analytic criterion, copied verbatim from
# baoguangsheng/fast-detect-gpt, scripts/fast_detect_gpt.py (get_sampling_discrepancy_analytic).
def official_fdg_analytic(logits_ref, logits_score, labels):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    labels = labels.unsqueeze(-1) if labels.ndim == logits_score.ndim - 1 else labels
    lprobs_score = torch.log_softmax(logits_score, dim=-1)
    probs_ref = torch.softmax(logits_ref, dim=-1)
    log_likelihood = lprobs_score.gather(dim=-1, index=labels).squeeze(-1)
    mean_ref = (probs_ref * lprobs_score).sum(dim=-1)
    var_ref = (probs_ref * torch.square(lprobs_score)).sum(dim=-1) - torch.square(mean_ref)
    discrepancy = (log_likelihood.sum(dim=-1) - mean_ref.sum(dim=-1)) / var_ref.sum(dim=-1).sqrt()
    discrepancy = discrepancy.mean()
    return discrepancy.item()


# ---- Official Binoculars metrics (ahans30/Binoculars, binoculars/metrics.py), for one
# unpadded sequence. perplexity() shifts logits/labels; entropy() does not shift.
_CE = torch.nn.CrossEntropyLoss(reduction="none")


def official_perplexity(input_ids, logits):
    shifted_logits = logits[..., :-1, :].contiguous()
    shifted_labels = input_ids[..., 1:].contiguous()
    return _CE(shifted_logits.transpose(1, 2), shifted_labels).mean(1).item()


def official_entropy(p_logits, q_logits):
    vocab = p_logits.shape[-1]
    p_proba = torch.softmax(p_logits, -1).view(-1, vocab)
    ce = _CE(input=q_logits.reshape(-1, vocab), target=p_proba)
    return ce.mean().item()


def _row_arrays(stats, valid, r):
    m = valid[r]
    return {k: stats[k][r][m].numpy() for k in TOKEN_ARRAYS}


def test_token_stats_match_naive_loop():
    lo, lp, ids = _random_batch()
    stats, valid = token_stats(lo, lp, ids, chunk=2)
    B, T, V = lo.shape
    for b in range(B):
        for t in range(T - 1):
            y = ids[b, t + 1].item()
            po = torch.softmax(lo[b, t].double(), -1)
            pp = torch.softmax(lp[b, t].double(), -1)
            lpo, lpp = po.log(), pp.log()
            rank = int((lpo > lpo[y]).sum()) + 1
            mu = (pp * lpo).sum()
            exp = {
                "logp_obs": lpo[y], "logp_perf": lpp[y], "logrank_obs": np.log(rank),
                "entropy_obs": -(po * lpo).sum(), "xent_obs_perf": -(po * lpp).sum(),
                "fdg_mu": mu, "fdg_var": (pp * lpo**2).sum() - mu**2,
            }
            for k, v in exp.items():
                assert float(stats[k][b, t]) == pytest.approx(float(v), rel=1e-4, abs=1e-4), k
    assert valid.all()


def test_fast_detectgpt_matches_official_code():
    lo, lp, ids = _random_batch(B=4, T=30, V=80, seed=1)
    stats, valid = token_stats(lo, lp, ids)
    for b in range(4):
        ours = aggregate(_row_arrays(stats, valid, b))["fast_detectgpt"]
        # reference = sampling model = performer; scoring model = observer
        ref = official_fdg_analytic(lp[b:b + 1, :-1], lo[b:b + 1, :-1], ids[b:b + 1, 1:])
        assert ours == pytest.approx(ref, rel=1e-4)


def test_fast_detectgpt_analytic_matches_sampling():
    """Monte Carlo check of App. B: mean/var of log p_obs(x~) for x~ ~ p_perf."""
    lo, lp, ids = _random_batch(B=1, T=6, V=20, seed=2)
    stats, _ = token_stats(lo, lp, ids)
    g = torch.Generator().manual_seed(0)
    n = 200_000
    for t in range(5):
        pp = torch.softmax(lp[0, t].double(), -1)
        lpo = torch.log_softmax(lo[0, t].double(), -1)
        samples = lpo[torch.multinomial(pp, n, replacement=True, generator=g)]
        assert float(stats["fdg_mu"][0, t]) == pytest.approx(samples.mean().item(), abs=0.02)
        assert float(stats["fdg_var"][0, t]) == pytest.approx(samples.var().item(), rel=0.03)


def test_binoculars_matches_paper_and_official_code():
    lo, lp, ids = _random_batch(B=2, T=25, V=60, seed=3)
    stats, valid = token_stats(lo, lp, ids)
    for b in range(2):
        feats = aggregate(_row_arrays(stats, valid, b))
        # Paper Eq. (2)-(4): observer log-PPL / cross-PPL(observer probs, performer log-probs)
        lpo = torch.log_softmax(lo[b, :-1].double(), -1)
        lpp = torch.log_softmax(lp[b, :-1].double(), -1)
        log_ppl = -lpo.gather(-1, ids[b, 1:, None]).mean()
        x_ppl = -(lpo.exp() * lpp).sum(-1).mean()
        assert feats["binoculars"] == pytest.approx((log_ppl / x_ppl).item(), rel=1e-4)
        assert feats["binoculars_score"] == pytest.approx(-feats["binoculars"])
        # Official code: ppl = perplexity(performer), x_ppl = entropy(observer, performer).
        # The official entropy() also averages the last position (which predicts nothing);
        # we restrict it to the T-1 predicted positions, as in the paper's Eq. (3).
        ppl = official_perplexity(ids[b:b + 1], lp[b:b + 1])
        x = official_entropy(lo[b:b + 1, :-1], lp[b:b + 1, :-1])
        assert x == pytest.approx(x_ppl.item(), rel=1e-4)
        assert -feats["binoculars_code_score"] == pytest.approx(ppl / x, rel=1e-4)


def test_features_definitions():
    rng = np.random.default_rng(0)
    arrays = {k: rng.normal(size=40).astype(np.float32) for k in TOKEN_ARRAYS}
    arrays["fdg_var"] = np.abs(arrays["fdg_var"]) + 0.1
    arrays["xent_obs_perf"] = np.abs(arrays["xent_obs_perf"]) + 1.0
    f = aggregate(arrays)
    nll = -arrays["logp_obs"].astype(float)
    assert f["mean_logp"] == pytest.approx(arrays["logp_obs"].mean(), rel=1e-6)
    assert f["mean_logrank"] == pytest.approx(arrays["logrank_obs"].mean(), rel=1e-6)
    assert f["mean_entropy"] == pytest.approx(arrays["entropy_obs"].mean(), rel=1e-6)
    assert f["burstiness"] == pytest.approx(nll.std(), rel=1e-6)
    assert f["binoculars"] == pytest.approx(nll.mean() / arrays["xent_obs_perf"].mean(), rel=1e-6)
    # prefixes use only the first k positions
    g = aggregate(arrays, max_positions=10)
    assert g["n_positions"] == 10
    assert g["mean_logp"] == pytest.approx(arrays["logp_obs"][:10].mean(), rel=1e-6)


def test_rank_is_one_for_argmax_token():
    lo, lp, ids = _random_batch(B=1, T=8, V=30, seed=4)
    ids[0, 1:] = lo[0, :-1].argmax(-1)
    stats, _ = token_stats(lo, lp, ids)
    assert torch.allclose(stats["logrank_obs"], torch.zeros_like(stats["logrank_obs"]))


def test_padding_does_not_change_stats():
    lo, lp, ids = _random_batch(B=2, T=10, V=40, seed=5)
    att = torch.ones_like(ids)
    att[1, 6:] = 0   # row 1 has 6 real tokens
    stats, valid = token_stats(lo, lp, ids, att)
    assert valid[1].sum() == 5 and valid[0].sum() == 9
    alone, _ = token_stats(lo[1:, :6], lp[1:, :6], ids[1:, :6])
    for k in TOKEN_ARRAYS:
        assert torch.allclose(stats[k][1][valid[1]], alone[k][0], atol=1e-5)
