## pr_auc by share of labels

| model                          | 100%          | 10%           | 1%            |
|:-------------------------------|:--------------|:--------------|:--------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |               |               |
| Graph autoencoder (no labels)  | 0.014 ± 0.003 |               |               |
| XGBoost: transaction only      | 0.074 ± 0.001 | 0.048 ± 0.005 | 0.009 ± 0.006 |
| + account history              | 0.278 ± 0.007 | 0.205 ± 0.016 | 0.027 ± 0.021 |
| + graph features               | 0.451 ± 0.010 | 0.316 ± 0.020 | 0.057 ± 0.037 |
| GraphSAGE                      | 0.284 ± 0.070 | 0.116 ± 0.010 | 0.042 ± 0.020 |
| XGBoost graph + anomaly errors | 0.459 ± 0.012 | 0.310 ± 0.027 | 0.056 ± 0.032 |
| Fusion: errors + embeddings    | 0.449 ± 0.015 | 0.270 ± 0.031 | 0.050 ± 0.031 |

## pr_auc per pattern, averaged over the 8 patterns

| model                         | seen           | unseen         |
|:------------------------------|:---------------|:---------------|
| Autoencoder (no labels)       |                | 0.000 (1 seed) |
| Graph autoencoder (no labels) |                | 0.002 (1 seed) |
| + graph features              | 0.304 (1 seed) | 0.282 (1 seed) |
| GraphSAGE                     | 0.047 (1 seed) | 0.054 (1 seed) |
| Fusion: errors + embeddings   | 0.333 (1 seed) | 0.302 (1 seed) |

## recall@1000 by share of labels

| model                          | 100%          | 10%           | 1%            |
|:-------------------------------|:--------------|:--------------|:--------------|
| Autoencoder (no labels)        | 0.008 ± 0.004 |               |               |
| Graph autoencoder (no labels)  | 0.062 ± 0.010 |               |               |
| XGBoost: transaction only      | 0.150 ± 0.003 | 0.106 ± 0.020 | 0.009 ± 0.010 |
| + account history              | 0.353 ± 0.002 | 0.293 ± 0.014 | 0.062 ± 0.044 |
| + graph features               | 0.474 ± 0.003 | 0.382 ± 0.021 | 0.104 ± 0.062 |
| GraphSAGE                      | 0.347 ± 0.051 | 0.200 ± 0.013 | 0.095 ± 0.042 |
| XGBoost graph + anomaly errors | 0.481 ± 0.006 | 0.373 ± 0.025 | 0.096 ± 0.063 |
| Fusion: errors + embeddings    | 0.467 ± 0.011 | 0.348 ± 0.030 | 0.099 ± 0.055 |

## recall@1000 per pattern, averaged over the 8 patterns

| model                         | seen           | unseen         |
|:------------------------------|:---------------|:---------------|
| Autoencoder (no labels)       |                | 0.018 (1 seed) |
| Graph autoencoder (no labels) |                | 0.100 (1 seed) |
| + graph features              | 0.787 (1 seed) | 0.777 (1 seed) |
| GraphSAGE                     | 0.475 (1 seed) | 0.458 (1 seed) |
| Fusion: errors + embeddings   | 0.761 (1 seed) | 0.744 (1 seed) |
