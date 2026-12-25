## pr_auc by share of labels

| model                          | 100%           |
|:-------------------------------|:---------------|
| Autoencoder (no labels)        | 0.003 (1 seed) |
| Graph autoencoder (no labels)  | 0.012 (1 seed) |
| XGBoost: transaction only      | 0.075 (1 seed) |
| + account history              | 0.280 (1 seed) |
| + graph features               | 0.447 (1 seed) |
| XGBoost graph + anomaly errors | 0.438 (1 seed) |
| Fusion: errors + embeddings    | 0.451 (1 seed) |

## recall@1000 by share of labels

| model                          | 100%           |
|:-------------------------------|:---------------|
| Autoencoder (no labels)        | 0.012 (1 seed) |
| Graph autoencoder (no labels)  | 0.069 (1 seed) |
| XGBoost: transaction only      | 0.149 (1 seed) |
| + account history              | 0.354 (1 seed) |
| + graph features               | 0.471 (1 seed) |
| XGBoost graph + anomaly errors | 0.476 (1 seed) |
| Fusion: errors + embeddings    | 0.473 (1 seed) |
