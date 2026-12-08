# Supplementary tables

## Paired comparison (same resampled AI test texts, each detector at its own calibrated threshold)

| Fold            | Comparison                                | TPR difference, points [95% CI]   | p (two-sided, bootstrap)   |
|:----------------|:------------------------------------------|:----------------------------------|:---------------------------|
| in_distribution | Hybrid (5 features + LR) - Binoculars     | +12.4 [+10.7, +14.3]              | <0.001                     |
| in_distribution | Hybrid (5 features + LR) - Fast-DetectGPT | +9.9 [+8.1, +11.7]                | <0.001                     |
| lofo_GPT        | Hybrid (5 features + LR) - Binoculars     | +5.9 [+3.8, +7.9]                 | <0.001                     |
| lofo_GPT        | Hybrid (5 features + LR) - Fast-DetectGPT | +2.9 [+0.8, +5.1]                 | 0.010                      |
| lofo_Llama      | Hybrid (5 features + LR) - Binoculars     | +8.2 [+5.5, +10.9]                | <0.001                     |
| lofo_Llama      | Hybrid (5 features + LR) - Fast-DetectGPT | +4.9 [+2.4, +7.4]                 | <0.001                     |
| lofo_Mistral    | Hybrid (5 features + LR) - Binoculars     | +24.5 [+20.2, +29.2]              | <0.001                     |
| lofo_Mistral    | Hybrid (5 features + LR) - Fast-DetectGPT | +11.5 [+7.0, +16.2]               | <0.001                     |
| lofo_MPT        | Hybrid (5 features + LR) - Binoculars     | +14.9 [+11.3, +19.2]              | <0.001                     |
| lofo_MPT        | Hybrid (5 features + LR) - Fast-DetectGPT | -2.6 [-7.0, +1.7]                 | 0.274                      |
| lofo_Cohere     | Hybrid (5 features + LR) - Binoculars     | +4.7 [+0.8, +8.5]                 | 0.018                      |
| lofo_Cohere     | Hybrid (5 features + LR) - Fast-DetectGPT | +4.9 [+0.8, +9.3]                 | 0.024                      |
| lofo_Qwen       | Hybrid (5 features + LR) - Binoculars     | +0.5 [-1.7, +2.6]                 | 0.680                      |
| lofo_Qwen       | Hybrid (5 features + LR) - Fast-DetectGPT | -0.7 [-3.1, +1.9]                 | 0.600                      |
| lofo_Gemma      | Hybrid (5 features + LR) - Binoculars     | +9.9 [+5.3, +14.6]                | <0.001                     |
| lofo_Gemma      | Hybrid (5 features + LR) - Fast-DetectGPT | +22.6 [+18.5, +26.4]              | <0.001                     |

## Diagnostics (not detectors of interest)

| Held-out family   | Diagnostic   |   TPR@1%FPR % |   AUROC |   Test FPR % |
|:------------------|:-------------|--------------:|--------:|-------------:|
| all (in-dist.)    | length_only  |          17   |   0.571 |         0.83 |
| GPT               | length_only  |          22.4 |   0.54  |         0.83 |
| Llama             | length_only  |           4.5 |   0.467 |         0.83 |
| Mistral           | length_only  |          18.8 |   0.572 |         0.83 |
| MPT               | length_only  |          52.3 |   0.751 |         0.83 |
| Cohere            | length_only  |          17.9 |   0.619 |         0.83 |
| Qwen              | length_only  |          19.4 |   0.656 |         0.83 |
| Gemma             | length_only  |           4.3 |   0.587 |         0.83 |

## Logistic regression: inner group-CV AUROC per C (training rows only)

|        C |   in_distribution |   lofo_Cohere |   lofo_GPT |   lofo_Gemma |   lofo_Llama |   lofo_MPT |   lofo_Mistral |   lofo_Qwen |
|---------:|------------------:|--------------:|-----------:|-------------:|-------------:|-----------:|---------------:|------------:|
|     0.01 |            0.9454 |        0.9521 |     0.9715 |       0.9426 |       0.9322 |     0.9422 |         0.9419 |      0.9365 |
|     0.1  |            0.9518 |        0.9578 |     0.9747 |       0.9491 |       0.9405 |     0.9488 |         0.9484 |      0.9442 |
|     1    |            0.9558 |        0.9616 |     0.977  |       0.954  |       0.9454 |     0.953  |         0.9527 |      0.949  |
|    10    |            0.9562 |        0.9621 |     0.9774 |       0.9547 |       0.9459 |     0.9534 |         0.9532 |      0.9495 |
|   100    |            0.9562 |        0.9621 |     0.9774 |       0.9547 |       0.9459 |     0.9534 |         0.9533 |      0.9495 |
|  1000    |            0.9562 |        0.9621 |     0.9774 |       0.9547 |       0.9459 |     0.9534 |         0.9533 |      0.9495 |
| 10000    |            0.9562 |        0.9621 |     0.9774 |       0.9547 |       0.9459 |     0.9534 |         0.9533 |      0.9495 |
