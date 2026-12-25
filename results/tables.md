## pr_auc by share of labels

| model                          | 100%          |
|:-------------------------------|:--------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |
| Graph autoencoder (no labels)  | 0.012 ± 0.000 |
| XGBoost: transaction only      | 0.074 ± 0.000 |
| + account history              | 0.274 ± 0.008 |
| + graph features               | 0.452 ± 0.006 |
| GraphSAGE                      | 0.209 ± 0.007 |
| XGBoost graph + anomaly errors | 0.454 ± 0.022 |
| Fusion: errors + embeddings    | 0.440 ± 0.016 |

## recall@1000 by share of labels

| model                          | 100%          |
|:-------------------------------|:--------------|
| Autoencoder (no labels)        | 0.011 ± 0.001 |
| Graph autoencoder (no labels)  | 0.058 ± 0.016 |
| XGBoost: transaction only      | 0.147 ± 0.001 |
| + account history              | 0.353 ± 0.001 |
| + graph features               | 0.473 ± 0.004 |
| GraphSAGE                      | 0.292 ± 0.002 |
| XGBoost graph + anomaly errors | 0.482 ± 0.009 |
| Fusion: errors + embeddings    | 0.469 ± 0.005 |
