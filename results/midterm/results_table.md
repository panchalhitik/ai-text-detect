# Results

Scorer pair: observer `Qwen/Qwen3-1.7B-Base`, performer `Qwen/Qwen3-1.7B`. Threshold = 99th percentile of each detector's scores on human calibration texts. TPR@1%FPR = TPR at that threshold; 'Test FPR' = actual FPR on human test texts; 'TPR@1%FPR (ROC)' = read off the test ROC curve (sanity check). 95% CIs: 1000 bootstrap resamples of the test set. Config fingerprint `9c8fff61dbf6`, git `21ad4bc81ad9a372496eb2ca852c569521b39daf`.

| Held-out family   | Detector                 | TPR@1%FPR % [95% CI]   | AUROC [95% CI]       |   Test FPR % |   TPR@1%FPR (ROC) % | n AI / n human   |
|:------------------|:-------------------------|:-----------------------|:---------------------|-------------:|--------------------:|:-----------------|
| all (in-dist.)    | Hybrid (5 features + LR) | 61.5 [58.8, 64.3]      | 0.935 [0.926, 0.945] |         0.91 |                65.2 | 1192 / 1207      |
| all (in-dist.)    | Binoculars               | 46.2 [43.5, 49.0]      | 0.882 [0.868, 0.896] |         1.08 |                44.4 | 1192 / 1207      |
| all (in-dist.)    | Fast-DetectGPT           | 51.9 [49.1, 54.8]      | 0.902 [0.889, 0.915] |         0.41 |                57.7 | 1192 / 1207      |
| GPT               | Hybrid (5 features + LR) | 27.4 [24.3, 30.7]      | 0.845 [0.828, 0.862] |         0.5  |                36   | 781 / 1207       |
| GPT               | Binoculars               | 20.6 [17.8, 23.6]      | 0.740 [0.717, 0.763] |         1.08 |                19.5 | 781 / 1207       |
| GPT               | Fast-DetectGPT           | 23.6 [20.5, 26.2]      | 0.779 [0.758, 0.801] |         0.41 |                28.4 | 781 / 1207       |
| Llama             | Hybrid (5 features + LR) | 83.5 [79.8, 86.8]      | 0.991 [0.987, 0.994] |         0.91 |                85   | 401 / 1207       |
| Llama             | Binoculars               | 80.0 [76.1, 84.3]      | 0.991 [0.987, 0.994] |         1.08 |                77.6 | 401 / 1207       |
| Llama             | Fast-DetectGPT           | 84.0 [80.3, 87.5]      | 0.990 [0.985, 0.994] |         0.41 |                87.8 | 401 / 1207       |
| Mistral           | Hybrid (5 features + LR) | 79.5 [75.5, 83.2]      | 0.984 [0.977, 0.990] |         0.91 |                83   | 400 / 1207       |
| Mistral           | Binoculars               | 51.7 [47.0, 56.8]      | 0.946 [0.933, 0.957] |         1.08 |                49.2 | 400 / 1207       |
| Mistral           | Fast-DetectGPT           | 64.8 [60.0, 69.8]      | 0.974 [0.966, 0.981] |         0.41 |                72.5 | 400 / 1207       |
| MPT               | Hybrid (5 features + LR) | 78.2 [74.3, 82.0]      | 0.981 [0.973, 0.987] |         0.91 |                80.8 | 417 / 1207       |
| MPT               | Binoculars               | 62.4 [57.6, 66.9]      | 0.959 [0.947, 0.970] |         1.08 |                60   | 417 / 1207       |
| MPT               | Fast-DetectGPT           | 79.9 [76.0, 83.7]      | 0.991 [0.988, 0.995] |         0.41 |                87.5 | 417 / 1207       |
| Cohere            | Hybrid (5 features + LR) | 43.5 [38.3, 47.9]      | 0.860 [0.835, 0.885] |         0.58 |                46.6 | 386 / 1207       |
| Cohere            | Binoculars               | 44.0 [39.1, 49.0]      | 0.904 [0.884, 0.923] |         1.08 |                42.5 | 386 / 1207       |
| Cohere            | Fast-DetectGPT           | 43.8 [38.9, 48.4]      | 0.895 [0.876, 0.915] |         0.41 |                49   | 386 / 1207       |
