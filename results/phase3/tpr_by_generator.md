# TPR at the calibrated threshold, per generator

|                                              |   binoculars |   char_ngram |   fast_detectgpt |   hybrid_logreg |   length_only |   roberta |   roberta_seed1 |   roberta_seed2 |
|:---------------------------------------------|-------------:|-------------:|-----------------:|----------------:|--------------:|----------:|----------------:|----------------:|
| ('in_distribution', 'chatgpt')               |         35.6 |         97.6 |             40.9 |            60.6 |          21.6 |      99   |            99   |            99   |
| ('in_distribution', 'cohere-chat')           |         41.5 |         68.8 |             42.9 |            50.2 |          16.6 |      93.7 |            93.2 |            94.1 |
| ('in_distribution', 'gemma-3-1b-it')         |         33.4 |        100   |             24.3 |            50.5 |           4.3 |     100   |           100   |           100   |
| ('in_distribution', 'gpt4')                  |          1.6 |         98.9 |              1.6 |             5.8 |          21.1 |      98.4 |            99.5 |            98.4 |
| ('in_distribution', 'llama-3.2-3b-instruct') |         66.9 |         97.7 |             71.8 |            78.7 |           6.9 |      99.3 |            99.7 |            99.7 |
| ('in_distribution', 'llama-chat')            |         79.2 |         99   |             84.9 |            90.6 |           0.5 |     100   |           100   |            99.5 |
| ('in_distribution', 'mistral-chat')          |         52.6 |         91.7 |             63   |            76.6 |          17.7 |      99   |            99.5 |           100   |
| ('in_distribution', 'mpt-chat')              |         66.3 |         95.6 |             77.6 |            77.1 |          54.1 |      99   |            99   |            99   |
| ('in_distribution', 'qwen3-4b')              |         91.1 |         99.3 |             90.5 |            93.1 |          19.7 |      98.7 |            99   |            98.7 |
| ('lofo_Cohere', 'cohere-chat')               |         44   |         62.7 |             43.8 |            48.7 |          17.9 |      89.4 |            85.2 |            88.9 |
| ('lofo_GPT', 'chatgpt')                      |         39.3 |         97   |             44.8 |            49.5 |          24.1 |      99.3 |            99   |            99   |
| ('lofo_GPT', 'gpt4')                         |          0.8 |         97.4 |              1.1 |             2.1 |          20.6 |      99.2 |            98.4 |            98.4 |
| ('lofo_Gemma', 'gemma-3-1b-it')              |         34.9 |        100   |             22.1 |            44.7 |           4.3 |     100   |           100   |           100   |
| ('lofo_Llama', 'llama-3.2-3b-instruct')      |         69.6 |         97.4 |             72.5 |            79.9 |           6.8 |      99.5 |            99.3 |            99.5 |
| ('lofo_Llama', 'llama-chat')                 |         80   |         97.5 |             84   |            85.3 |           1   |     100   |            99.8 |            99.8 |
| ('lofo_MPT', 'mpt-chat')                     |         62.4 |         93.3 |             79.9 |            77.2 |          52.3 |      99.3 |            98.6 |            98.8 |
| ('lofo_Mistral', 'mistral-chat')             |         51.7 |         92   |             64.8 |            76.2 |          18.8 |      99.5 |            99.5 |            99.2 |
| ('lofo_Qwen', 'qwen3-4b')                    |         91.2 |         90.6 |             92.3 |            91.7 |          19.4 |      98.8 |            98.1 |            98.8 |
