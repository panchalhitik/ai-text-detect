# Supplementary tables

## Paired comparison (same resampled AI test texts, each detector at its own calibrated threshold)

| Fold            | Comparison                                | TPR difference, points [95% CI]   | p (two-sided, bootstrap)   |
|:----------------|:------------------------------------------|:----------------------------------|:---------------------------|
| in_distribution | Hybrid (5 features + LR) - Binoculars     | +15.3 [+12.7, +17.7]              | <0.001                     |
| in_distribution | Hybrid (5 features + LR) - Fast-DetectGPT | +9.6 [+7.2, +12.1]                | <0.001                     |
| lofo_GPT        | Hybrid (5 features + LR) - Binoculars     | +6.8 [+4.7, +8.7]                 | <0.001                     |
| lofo_GPT        | Hybrid (5 features + LR) - Fast-DetectGPT | +3.8 [+1.5, +6.1]                 | 0.002                      |
| lofo_Llama      | Hybrid (5 features + LR) - Binoculars     | +3.5 [-1.0, +8.5]                 | 0.164                      |
| lofo_Llama      | Hybrid (5 features + LR) - Fast-DetectGPT | -0.5 [-4.0, +3.0]                 | 0.776                      |
| lofo_Mistral    | Hybrid (5 features + LR) - Binoculars     | +27.8 [+23.0, +33.0]              | <0.001                     |
| lofo_Mistral    | Hybrid (5 features + LR) - Fast-DetectGPT | +14.8 [+10.2, +19.5]              | <0.001                     |
| lofo_MPT        | Hybrid (5 features + LR) - Binoculars     | +15.8 [+11.5, +20.6]              | <0.001                     |
| lofo_MPT        | Hybrid (5 features + LR) - Fast-DetectGPT | -1.7 [-6.0, +2.6]                 | 0.510                      |
| lofo_Cohere     | Hybrid (5 features + LR) - Binoculars     | -0.5 [-4.4, +3.4]                 | 0.908                      |
| lofo_Cohere     | Hybrid (5 features + LR) - Fast-DetectGPT | -0.3 [-4.1, +3.6]                 | 0.964                      |

## Diagnostics (not detectors of interest)

| Held-out family   | Diagnostic   |   TPR@1%FPR % |   AUROC |   Test FPR % |
|:------------------|:-------------|--------------:|--------:|-------------:|
| all (in-dist.)    | length_only  |          22.2 |   0.557 |         0.83 |
| GPT               | length_only  |          22.4 |   0.54  |         0.83 |
| Llama             | length_only  |           1   |   0.35  |         0.83 |
| Mistral           | length_only  |          18.8 |   0.572 |         0.83 |
| MPT               | length_only  |          52.3 |   0.751 |         0.83 |
| Cohere            | length_only  |          17.9 |   0.619 |         0.83 |

## Logistic regression: inner group-CV AUROC per C (training rows only)

|        C |   in_distribution |   lofo_Cohere |   lofo_GPT |   lofo_Llama |   lofo_MPT |   lofo_Mistral |
|---------:|------------------:|--------------:|-----------:|-------------:|-----------:|---------------:|
|     0.01 |            0.9188 |        0.9301 |     0.9599 |       0.9041 |     0.9079 |         0.9068 |
|     0.1  |            0.929  |        0.9394 |     0.9645 |       0.9171 |     0.9194 |         0.9185 |
|     1    |            0.9362 |        0.9463 |     0.9682 |       0.9257 |     0.9274 |         0.9272 |
|    10    |            0.937  |        0.9471 |     0.9689 |       0.9266 |     0.9283 |         0.9283 |
|   100    |            0.9371 |        0.9472 |     0.9689 |       0.9266 |     0.9284 |         0.9284 |
|  1000    |            0.9371 |        0.9472 |     0.9689 |       0.9266 |     0.9284 |         0.9284 |
| 10000    |            0.9371 |        0.9472 |     0.9689 |       0.9266 |     0.9284 |         0.9284 |
