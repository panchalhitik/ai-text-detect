# TPR at the calibrated threshold, per generator

|                                     |   binoculars |   fast_detectgpt |   hybrid_logreg |   length_only |
|:------------------------------------|-------------:|-----------------:|----------------:|--------------:|
| ('in_distribution', 'chatgpt')      |         35.6 |             40.9 |            63   |          21.6 |
| ('in_distribution', 'cohere-chat')  |         41.5 |             42.9 |            52.2 |          16.6 |
| ('in_distribution', 'gpt4')         |          1.6 |              1.6 |             7.9 |          21.1 |
| ('in_distribution', 'llama-chat')   |         79.2 |             84.9 |            88.5 |           0.5 |
| ('in_distribution', 'mistral-chat') |         52.6 |             63   |            77.1 |          17.7 |
| ('in_distribution', 'mpt-chat')     |         66.3 |             77.6 |            79   |          54.1 |
| ('lofo_Cohere', 'cohere-chat')      |         44   |             43.8 |            43.5 |          17.9 |
| ('lofo_GPT', 'chatgpt')             |         39.3 |             44.8 |            50.7 |          24.1 |
| ('lofo_GPT', 'gpt4')                |          0.8 |              1.1 |             2.6 |          20.6 |
| ('lofo_Llama', 'llama-chat')        |         80   |             84   |            83.5 |           1   |
| ('lofo_MPT', 'mpt-chat')            |         62.4 |             79.9 |            78.2 |          52.3 |
| ('lofo_Mistral', 'mistral-chat')    |         51.7 |             64.8 |            79.5 |          18.8 |
