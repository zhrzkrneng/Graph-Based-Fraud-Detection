## pr_auc by share of labels

| model                          | 100%          | 10%           | 1%            |
|:-------------------------------|:--------------|:--------------|:--------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |               |               |
| Graph autoencoder (no labels)  | 0.014 ± 0.003 |               |               |
| XGBoost: transaction only      | 0.074 ± 0.001 | 0.050 ± 0.004 | 0.004 ± 0.002 |
| + account history              | 0.278 ± 0.007 | 0.205 ± 0.018 | 0.013 ± 0.006 |
| + graph features               | 0.451 ± 0.010 | 0.316 ± 0.024 | 0.032 ± 0.017 |
| GraphSAGE                      | 0.284 ± 0.070 | 0.114 ± 0.011 | 0.030 ± 0.017 |
| XGBoost graph + anomaly errors | 0.459 ± 0.012 | 0.297 ± 0.028 | 0.035 ± 0.017 |
| Fusion: errors + embeddings    | 0.449 ± 0.015 | 0.263 ± 0.033 | 0.030 ± 0.018 |

## recall@1000 by share of labels

| model                          | 100%          | 10%           | 1%            |
|:-------------------------------|:--------------|:--------------|:--------------|
| Autoencoder (no labels)        | 0.008 ± 0.004 |               |               |
| Graph autoencoder (no labels)  | 0.062 ± 0.010 |               |               |
| XGBoost: transaction only      | 0.150 ± 0.003 | 0.107 ± 0.023 | 0.002 ± 0.002 |
| + account history              | 0.353 ± 0.002 | 0.292 ± 0.016 | 0.033 ± 0.020 |
| + graph features               | 0.474 ± 0.003 | 0.383 ± 0.024 | 0.065 ± 0.043 |
| GraphSAGE                      | 0.347 ± 0.051 | 0.195 ± 0.016 | 0.073 ± 0.026 |
| XGBoost graph + anomaly errors | 0.481 ± 0.006 | 0.364 ± 0.029 | 0.056 ± 0.043 |
| Fusion: errors + embeddings    | 0.467 ± 0.011 | 0.342 ± 0.033 | 0.069 ± 0.049 |
