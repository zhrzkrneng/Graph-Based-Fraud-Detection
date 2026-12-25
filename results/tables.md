## pr_auc by share of labels

| model                          | 100%          | 10%           | 1%            |
|:-------------------------------|:--------------|:--------------|:--------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |               |               |
| Graph autoencoder (no labels)  | 0.014 ± 0.003 |               |               |
| XGBoost: transaction only      | 0.074 ± 0.001 | 0.048 ± 0.003 | 0.005 ± 0.002 |
| + account history              | 0.278 ± 0.007 | 0.199 ± 0.015 | 0.012 ± 0.008 |
| + graph features               | 0.451 ± 0.010 | 0.311 ± 0.026 | 0.041 ± 0.008 |
| GraphSAGE                      | 0.284 ± 0.070 | 0.119 ± 0.012 | 0.033 ± 0.022 |
| XGBoost graph + anomaly errors | 0.459 ± 0.012 | 0.300 ± 0.038 | 0.044 ± 0.010 |
| Fusion: errors + embeddings    | 0.449 ± 0.015 | 0.270 ± 0.044 | 0.041 ± 0.002 |

## recall@1000 by share of labels

| model                          | 100%          | 10%           | 1%            |
|:-------------------------------|:--------------|:--------------|:--------------|
| Autoencoder (no labels)        | 0.008 ± 0.004 |               |               |
| Graph autoencoder (no labels)  | 0.062 ± 0.010 |               |               |
| XGBoost: transaction only      | 0.150 ± 0.003 | 0.101 ± 0.024 | 0.001 ± 0.000 |
| + account history              | 0.353 ± 0.002 | 0.284 ± 0.005 | 0.027 ± 0.025 |
| + graph features               | 0.474 ± 0.003 | 0.375 ± 0.022 | 0.089 ± 0.008 |
| GraphSAGE                      | 0.347 ± 0.051 | 0.201 ± 0.018 | 0.081 ± 0.032 |
| XGBoost graph + anomaly errors | 0.481 ± 0.006 | 0.374 ± 0.033 | 0.076 ± 0.038 |
| Fusion: errors + embeddings    | 0.467 ± 0.011 | 0.345 ± 0.047 | 0.098 ± 0.001 |
