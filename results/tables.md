## pr_auc by share of labels

| model                          | 100%          |
|:-------------------------------|:--------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |
| Graph autoencoder (no labels)  | 0.013 ± 0.001 |
| XGBoost: transaction only      | 0.074 ± 0.000 |
| + account history              | 0.275 ± 0.006 |
| + graph features               | 0.452 ± 0.004 |
| GraphSAGE                      | 0.245 ± 0.063 |
| XGBoost graph + anomaly errors | 0.457 ± 0.017 |
| Fusion: errors + embeddings    | 0.450 ± 0.021 |

## recall@1000 by share of labels

| model                          | 100%          |
|:-------------------------------|:--------------|
| Autoencoder (no labels)        | 0.010 ± 0.001 |
| Graph autoencoder (no labels)  | 0.062 ± 0.013 |
| XGBoost: transaction only      | 0.150 ± 0.004 |
| + account history              | 0.353 ± 0.001 |
| + graph features               | 0.474 ± 0.003 |
| GraphSAGE                      | 0.318 ± 0.045 |
| XGBoost graph + anomaly errors | 0.483 ± 0.006 |
| Fusion: errors + embeddings    | 0.472 ± 0.007 |
