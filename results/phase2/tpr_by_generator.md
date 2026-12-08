# TPR at the calibrated threshold, per generator

|                                              |   binoculars |   fast_detectgpt |   hybrid_logreg |   length_only |
|:---------------------------------------------|-------------:|-----------------:|----------------:|--------------:|
| ('in_distribution', 'chatgpt')               |         35.6 |             40.9 |            60.6 |          21.6 |
| ('in_distribution', 'cohere-chat')           |         41.5 |             42.9 |            50.2 |          16.6 |
| ('in_distribution', 'gemma-3-1b-it')         |         33.4 |             24.3 |            50.5 |           4.3 |
| ('in_distribution', 'gpt4')                  |          1.6 |              1.6 |             5.8 |          21.1 |
| ('in_distribution', 'llama-3.2-3b-instruct') |         66.9 |             71.8 |            78.7 |           6.9 |
| ('in_distribution', 'llama-chat')            |         79.2 |             84.9 |            90.6 |           0.5 |
| ('in_distribution', 'mistral-chat')          |         52.6 |             63   |            76.6 |          17.7 |
| ('in_distribution', 'mpt-chat')              |         66.3 |             77.6 |            77.1 |          54.1 |
| ('in_distribution', 'qwen3-4b')              |         91.1 |             90.5 |            93.1 |          19.7 |
| ('lofo_Cohere', 'cohere-chat')               |         44   |             43.8 |            48.7 |          17.9 |
| ('lofo_GPT', 'chatgpt')                      |         39.3 |             44.8 |            49.5 |          24.1 |
| ('lofo_GPT', 'gpt4')                         |          0.8 |              1.1 |             2.1 |          20.6 |
| ('lofo_Gemma', 'gemma-3-1b-it')              |         34.9 |             22.1 |            44.7 |           4.3 |
| ('lofo_Llama', 'llama-3.2-3b-instruct')      |         69.6 |             72.5 |            79.9 |           6.8 |
| ('lofo_Llama', 'llama-chat')                 |         80   |             84   |            85.3 |           1   |
| ('lofo_MPT', 'mpt-chat')                     |         62.4 |             79.9 |            77.2 |          52.3 |
| ('lofo_Mistral', 'mistral-chat')             |         51.7 |             64.8 |            76.2 |          18.8 |
| ('lofo_Qwen', 'qwen3-4b')                    |         91.2 |             92.3 |            91.7 |          19.4 |
