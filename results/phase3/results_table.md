# Results

Scorer pair: observer `Qwen/Qwen3-1.7B-Base`, performer `Qwen/Qwen3-1.7B`. Threshold = 99th percentile of each detector's scores on human calibration texts. TPR@1%FPR = TPR at that threshold; 'Test FPR' = actual FPR on human test texts; 'TPR@1%FPR (ROC)' = read off the test ROC curve (sanity check). 95% CIs: 1000 bootstrap resamples of the test set. Config fingerprint `ca3444ef0e15`, git `4c3f3e37fc6f294a923bd06acd4ae844820e94e7-dirty`.

| Held-out family   | Detector                 | TPR@1%FPR % [95% CI]   | AUROC [95% CI]       |   Test FPR % |   TPR@1%FPR (ROC) % | n AI / n human   |
|:------------------|:-------------------------|:-----------------------|:---------------------|-------------:|--------------------:|:-----------------|
| all (in-dist.)    | Hybrid (5 features + LR) | 66.3 [64.3, 68.3]      | 0.953 [0.947, 0.960] |         0.75 |                71   | 2107 / 1207      |
| all (in-dist.)    | Binoculars               | 53.9 [51.7, 56.0]      | 0.919 [0.909, 0.928] |         1.08 |                51.6 | 2107 / 1207      |
| all (in-dist.)    | Fast-DetectGPT           | 56.4 [54.2, 58.5]      | 0.929 [0.920, 0.938] |         0.41 |                62.6 | 2107 / 1207      |
| all (in-dist.)    | RoBERTa (fine-tuned)     | 98.7 [98.1, 99.1]      | 0.999 [0.999, 1.000] |         0.75 |                98.9 | 2107 / 1207      |
| GPT               | Hybrid (5 features + LR) | 26.5 [23.6, 29.7]      | 0.845 [0.827, 0.862] |         0.41 |                36.1 | 781 / 1207       |
| GPT               | Binoculars               | 20.6 [17.8, 23.6]      | 0.740 [0.717, 0.763] |         1.08 |                19.5 | 781 / 1207       |
| GPT               | Fast-DetectGPT           | 23.6 [20.5, 26.2]      | 0.779 [0.758, 0.801] |         0.41 |                28.4 | 781 / 1207       |
| GPT               | RoBERTa (fine-tuned)     | 99.2 [98.6, 99.7]      | 1.000 [0.999, 1.000] |         0.91 |                99.4 | 781 / 1207       |
| Llama             | Hybrid (5 features + LR) | 82.1 [79.6, 84.4]      | 0.988 [0.983, 0.992] |         0.83 |                88.3 | 987 / 1207       |
| Llama             | Binoculars               | 73.9 [71.1, 76.4]      | 0.980 [0.974, 0.985] |         1.08 |                70.7 | 987 / 1207       |
| Llama             | Fast-DetectGPT           | 77.2 [74.7, 79.6]      | 0.985 [0.980, 0.989] |         0.41 |                82.9 | 987 / 1207       |
| Llama             | RoBERTa (fine-tuned)     | 99.7 [99.3, 100.0]     | 1.000 [0.999, 1.000] |         1.41 |                99.5 | 987 / 1207       |
| Mistral           | Hybrid (5 features + LR) | 76.2 [72.2, 80.2]      | 0.984 [0.977, 0.990] |         0.66 |                83   | 400 / 1207       |
| Mistral           | Binoculars               | 51.7 [47.0, 56.8]      | 0.946 [0.933, 0.957] |         1.08 |                49.2 | 400 / 1207       |
| Mistral           | Fast-DetectGPT           | 64.8 [60.0, 69.8]      | 0.974 [0.966, 0.981] |         0.41 |                72.5 | 400 / 1207       |
| Mistral           | RoBERTa (fine-tuned)     | 99.5 [98.8, 100.0]     | 1.000 [0.999, 1.000] |         0.83 |                99.5 | 400 / 1207       |
| MPT               | Hybrid (5 features + LR) | 77.2 [73.1, 81.1]      | 0.981 [0.973, 0.987] |         0.75 |                82.3 | 417 / 1207       |
| MPT               | Binoculars               | 62.4 [57.6, 66.9]      | 0.959 [0.947, 0.970] |         1.08 |                60   | 417 / 1207       |
| MPT               | Fast-DetectGPT           | 79.9 [76.0, 83.7]      | 0.991 [0.988, 0.995] |         0.41 |                87.5 | 417 / 1207       |
| MPT               | RoBERTa (fine-tuned)     | 99.3 [98.3, 100.0]     | 1.000 [1.000, 1.000] |         1.16 |                98.8 | 417 / 1207       |
| Cohere            | Hybrid (5 features + LR) | 48.7 [43.8, 53.6]      | 0.878 [0.855, 0.902] |         0.75 |                51.3 | 386 / 1207       |
| Cohere            | Binoculars               | 44.0 [39.1, 49.0]      | 0.904 [0.884, 0.923] |         1.08 |                42.5 | 386 / 1207       |
| Cohere            | Fast-DetectGPT           | 43.8 [38.9, 48.4]      | 0.895 [0.876, 0.915] |         0.41 |                49   | 386 / 1207       |
| Cohere            | RoBERTa (fine-tuned)     | 89.4 [86.3, 92.5]      | 0.989 [0.981, 0.994] |         1.08 |                89.1 | 386 / 1207       |
| Qwen              | Hybrid (5 features + LR) | 91.7 [89.5, 93.9]      | 0.993 [0.989, 0.996] |         0.75 |                94   | 588 / 1207       |
| Qwen              | Binoculars               | 91.2 [88.8, 93.5]      | 0.993 [0.989, 0.996] |         1.08 |                90.3 | 588 / 1207       |
| Qwen              | Fast-DetectGPT           | 92.3 [90.0, 94.4]      | 0.998 [0.997, 0.999] |         0.41 |                96.4 | 588 / 1207       |
| Qwen              | RoBERTa (fine-tuned)     | 98.8 [97.8, 99.7]      | 0.999 [0.998, 1.000] |         1.41 |                98.6 | 588 / 1207       |
| Gemma             | Hybrid (5 features + LR) | 44.7 [40.6, 48.8]      | 0.961 [0.953, 0.969] |         0.66 |                52.9 | 588 / 1207       |
| Gemma             | Binoculars               | 34.9 [31.0, 38.4]      | 0.937 [0.925, 0.947] |         1.08 |                32.1 | 588 / 1207       |
| Gemma             | Fast-DetectGPT           | 22.1 [18.7, 25.5]      | 0.917 [0.904, 0.930] |         0.41 |                32.7 | 588 / 1207       |
| Gemma             | RoBERTa (fine-tuned)     | 100.0 [100.0, 100.0]   | 1.000 [1.000, 1.000] |         1.24 |               100   | 588 / 1207       |
