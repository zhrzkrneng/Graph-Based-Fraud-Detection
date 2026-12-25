## pr_auc by share of labels

| model                          | 100%          | 10%            | 1%             |
|:-------------------------------|:--------------|:---------------|:---------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |                |                |
| Graph autoencoder (no labels)  | 0.014 ± 0.003 |                |                |
| XGBoost: transaction only      | 0.074 ± 0.001 | 0.049 (1 seed) | 0.006 (1 seed) |
| + account history              | 0.278 ± 0.007 | 0.191 (1 seed) | 0.018 (1 seed) |
| + graph features               | 0.451 ± 0.010 | 0.291 (1 seed) | 0.047 (1 seed) |
| GraphSAGE                      | 0.284 ± 0.070 | 0.127 (1 seed) | 0.049 (1 seed) |
| XGBoost graph + anomaly errors | 0.459 ± 0.012 | 0.272 (1 seed) | 0.052 (1 seed) |
| Fusion: errors + embeddings    | 0.449 ± 0.015 | 0.239 (1 seed) | 0.042 (1 seed) |

## recall@1000 by share of labels

| model                          | 100%          | 10%            | 1%             |
|:-------------------------------|:--------------|:---------------|:---------------|
| Autoencoder (no labels)        | 0.008 ± 0.004 |                |                |
| Graph autoencoder (no labels)  | 0.062 ± 0.010 |                |                |
| XGBoost: transaction only      | 0.150 ± 0.003 | 0.115 (1 seed) | 0.001 (1 seed) |
| + account history              | 0.353 ± 0.002 | 0.278 (1 seed) | 0.045 (1 seed) |
| + graph features               | 0.474 ± 0.003 | 0.359 (1 seed) | 0.095 (1 seed) |
| GraphSAGE                      | 0.347 ± 0.051 | 0.213 (1 seed) | 0.104 (1 seed) |
| XGBoost graph + anomaly errors | 0.481 ± 0.006 | 0.350 (1 seed) | 0.103 (1 seed) |
| Fusion: errors + embeddings    | 0.467 ± 0.011 | 0.312 (1 seed) | 0.098 (1 seed) |
