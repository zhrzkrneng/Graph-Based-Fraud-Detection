## pr_auc by share of labels

| model                          | 100%          |
|:-------------------------------|:--------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |
| Graph autoencoder (no labels)  | 0.014 ± 0.003 |
| XGBoost: transaction only      | 0.074 ± 0.000 |
| + account history              | 0.278 ± 0.008 |
| + graph features               | 0.448 ± 0.008 |
| GraphSAGE                      | 0.265 ± 0.065 |
| XGBoost graph + anomaly errors | 0.459 ± 0.014 |
| Fusion: errors + embeddings    | 0.450 ± 0.017 |

## recall@1000 by share of labels

| model                          | 100%          |
|:-------------------------------|:--------------|
| Autoencoder (no labels)        | 0.008 ± 0.005 |
| Graph autoencoder (no labels)  | 0.063 ± 0.011 |
| XGBoost: transaction only      | 0.150 ± 0.003 |
| + account history              | 0.354 ± 0.002 |
| + graph features               | 0.473 ± 0.002 |
| GraphSAGE                      | 0.336 ± 0.051 |
| XGBoost graph + anomaly errors | 0.483 ± 0.005 |
| Fusion: errors + embeddings    | 0.471 ± 0.006 |
