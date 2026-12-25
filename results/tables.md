## pr_auc by share of labels

| model                          | 100%          | 10%           | 1%            |
|:-------------------------------|:--------------|:--------------|:--------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |               |               |
| Graph autoencoder (no labels)  | 0.014 ± 0.003 |               |               |
| XGBoost: transaction only      | 0.074 ± 0.001 | 0.048 ± 0.005 | 0.007 ± 0.006 |
| + account history              | 0.278 ± 0.007 | 0.205 ± 0.016 | 0.024 ± 0.022 |
| + graph features               | 0.451 ± 0.010 | 0.316 ± 0.020 | 0.046 ± 0.033 |
| GraphSAGE                      | 0.284 ± 0.070 | 0.113 ± 0.009 | 0.037 ± 0.019 |
| XGBoost graph + anomaly errors | 0.459 ± 0.012 | 0.305 ± 0.028 | 0.051 ± 0.034 |
| Fusion: errors + embeddings    | 0.449 ± 0.015 | 0.274 ± 0.034 | 0.045 ± 0.034 |

## recall@1000 by share of labels

| model                          | 100%          | 10%           | 1%            |
|:-------------------------------|:--------------|:--------------|:--------------|
| Autoencoder (no labels)        | 0.008 ± 0.004 |               |               |
| Graph autoencoder (no labels)  | 0.062 ± 0.010 |               |               |
| XGBoost: transaction only      | 0.150 ± 0.003 | 0.106 ± 0.020 | 0.006 ± 0.008 |
| + account history              | 0.353 ± 0.002 | 0.293 ± 0.014 | 0.055 ± 0.048 |
| + graph features               | 0.474 ± 0.003 | 0.382 ± 0.021 | 0.087 ± 0.056 |
| GraphSAGE                      | 0.347 ± 0.051 | 0.199 ± 0.015 | 0.078 ± 0.024 |
| XGBoost graph + anomaly errors | 0.481 ± 0.006 | 0.372 ± 0.029 | 0.084 ± 0.066 |
| Fusion: errors + embeddings    | 0.467 ± 0.011 | 0.351 ± 0.034 | 0.092 ± 0.061 |
