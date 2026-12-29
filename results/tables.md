## IBM AML: pr_auc by share of labels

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

## IBM AML: pr_auc per laundering pattern, averaged over the 8 patterns

| model                         | seen          | unseen        |
|:------------------------------|:--------------|:--------------|
| Autoencoder (no labels)       |               | 0.000 ± 0.000 |
| Graph autoencoder (no labels) |               | 0.003 ± 0.001 |
| + graph features              | 0.319 ± 0.013 | 0.281 ± 0.004 |
| GraphSAGE                     | 0.078 ± 0.052 | 0.046 ± 0.006 |
| Fusion: errors + embeddings   | 0.337 ± 0.031 | 0.304 ± 0.002 |

## IBM AML: recall@1000 by share of labels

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

## IBM AML: recall@1000 per laundering pattern, averaged over the 8 patterns

| model                         | seen          | unseen        |
|:------------------------------|:--------------|:--------------|
| Autoencoder (no labels)       |               | 0.019 ± 0.003 |
| Graph autoencoder (no labels) |               | 0.086 ± 0.018 |
| + graph features              | 0.789 ± 0.003 | 0.772 ± 0.008 |
| GraphSAGE                     | 0.523 ± 0.070 | 0.468 ± 0.009 |
| Fusion: errors + embeddings   | 0.765 ± 0.023 | 0.752 ± 0.013 |

## IBM AML: pr_auc of each day (diagnosis)

| model            | validation    | test          | day 7         | day 8         | day 9         | day 10        |
|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| + graph features | 0.533 ± 0.014 | 0.451 ± 0.010 | 0.557 ± 0.013 | 0.511 ± 0.015 | 0.403 ± 0.008 | 0.528 ± 0.025 |
| GraphSAGE        | 0.335 ± 0.075 | 0.281 ± 0.066 | 0.333 ± 0.088 | 0.338 ± 0.064 | 0.254 ± 0.062 | 0.316 ± 0.072 |

## IEEE-CIS: pr_auc by share of labels, and under a random split

| model                            | 100%          | 10%           | 1%            | random split   |
|:---------------------------------|:--------------|:--------------|:--------------|:---------------|
| Autoencoder (no labels)          | 0.051 ± 0.002 |               |               |                |
| XGBoost: transaction only        | 0.191 ± 0.007 | 0.172 ± 0.004 | 0.129 ± 0.011 | 0.422 ± 0.008  |
| + account history                | 0.187 ± 0.017 | 0.146 ± 0.013 | 0.111 ± 0.014 | 0.453 ± 0.005  |
| + graph features                 | 0.170 ± 0.014 | 0.122 ± 0.013 | 0.100 ± 0.019 | 0.545 ± 0.007  |
| XGBoost graph + anomaly errors   | 0.158 ± 0.017 | 0.120 ± 0.019 | 0.108 ± 0.019 |                |
| XGBoost history + vendor columns | 0.523 ± 0.004 | 0.459 ± 0.016 | 0.344 ± 0.027 |                |
| XGBoost graph + vendor columns   | 0.513 ± 0.006 | 0.444 ± 0.015 | 0.321 ± 0.045 |                |

## IEEE-CIS: recall@1000 by share of labels, and under a random split

| model                            | 100%          | 10%           | 1%            | random split   |
|:---------------------------------|:--------------|:--------------|:--------------|:---------------|
| Autoencoder (no labels)          | 0.000 ± 0.000 |               |               |                |
| XGBoost: transaction only        | 0.113 ± 0.003 | 0.108 ± 0.004 | 0.077 ± 0.011 | 0.202 ± 0.002  |
| + account history                | 0.101 ± 0.014 | 0.077 ± 0.018 | 0.053 ± 0.012 | 0.215 ± 0.003  |
| + graph features                 | 0.092 ± 0.009 | 0.054 ± 0.031 | 0.041 ± 0.021 | 0.248 ± 0.002  |
| XGBoost graph + anomaly errors   | 0.082 ± 0.020 | 0.035 ± 0.038 | 0.052 ± 0.033 |                |
| XGBoost history + vendor columns | 0.269 ± 0.002 | 0.260 ± 0.002 | 0.211 ± 0.023 |                |
| XGBoost graph + vendor columns   | 0.265 ± 0.002 | 0.257 ± 0.004 | 0.188 ± 0.040 |                |

## IEEE-CIS: pr_auc and account overlap

| model             | random: all   | random: account in training   | random: account not in training   | account-disjoint: all   |
|:------------------|:--------------|:------------------------------|:----------------------------------|:------------------------|
| Transaction only  | 0.422 ± 0.008 | 0.445 ± 0.011                 | 0.355 ± 0.006                     | 0.283 ± 0.013           |
| + account history | 0.453 ± 0.005 | 0.476 ± 0.007                 | 0.365 ± 0.009                     | 0.285 ± 0.015           |
| + graph features  | 0.545 ± 0.007 | 0.579 ± 0.008                 | 0.420 ± 0.010                     | 0.327 ± 0.021           |

## IEEE-CIS: roc_auc and account overlap

| model             | random: all   | random: account in training   | random: account not in training   | account-disjoint: all   |
|:------------------|:--------------|:------------------------------|:----------------------------------|:------------------------|
| Transaction only  | 0.883 ± 0.002 | 0.887 ± 0.002                 | 0.867 ± 0.007                     | 0.818 ± 0.007           |
| + account history | 0.892 ± 0.001 | 0.894 ± 0.001                 | 0.878 ± 0.004                     | 0.828 ± 0.016           |
| + graph features  | 0.911 ± 0.001 | 0.917 ± 0.001                 | 0.889 ± 0.005                     | 0.823 ± 0.013           |

## IEEE-CIS: fraud_rate and account overlap

| model             | random: all   | random: account in training   | random: account not in training   | account-disjoint: all   |
|:------------------|:--------------|:------------------------------|:----------------------------------|:------------------------|
| Transaction only  | 0.038 ± 0.001 | 0.041 ± 0.001                 | 0.029 ± 0.001                     | 0.037 ± 0.002           |
| + account history | 0.038 ± 0.001 | 0.041 ± 0.001                 | 0.029 ± 0.001                     | 0.037 ± 0.002           |
| + graph features  | 0.038 ± 0.001 | 0.041 ± 0.001                 | 0.029 ± 0.001                     | 0.037 ± 0.002           |

## IBM AML, 60/20/20 split of the AML paper: f1

| model                                       | validation    | test          | test, without days after the 10th   |
|:--------------------------------------------|:--------------|:--------------|:------------------------------------|
| Graph features of the main experiments      | 0.542 ± 0.005 | 0.559 ± 0.009 | 0.447 ± 0.013                       |
| + time windows, ACH activity, flow patterns | 0.675 ± 0.005 | 0.746 ± 0.007 | 0.634 ± 0.010                       |
| + risk of earlier transactions (two-stage)  | 0.682 ± 0.005 | 0.763 ± 0.006 | 0.644 ± 0.009                       |
| Time windows etc., without currency habits  | 0.609 ± 0.008 | 0.701 ± 0.007 | 0.569 ± 0.009                       |
| Two-stage, without currency habits          | 0.624 ± 0.004 | 0.718 ± 0.009 | 0.580 ± 0.010                       |

## IBM AML, 60/20/20 split of the AML paper: precision

| model                                       | validation    | test          | test, without days after the 10th   |
|:--------------------------------------------|:--------------|:--------------|:------------------------------------|
| Graph features of the main experiments      | 0.668 ± 0.050 | 0.662 ± 0.054 | 0.512 ± 0.061                       |
| + time windows, ACH activity, flow patterns | 0.866 ± 0.036 | 0.875 ± 0.035 | 0.829 ± 0.057                       |
| + risk of earlier transactions (two-stage)  | 0.878 ± 0.019 | 0.883 ± 0.017 | 0.838 ± 0.028                       |
| Time windows etc., without currency habits  | 0.775 ± 0.021 | 0.806 ± 0.027 | 0.695 ± 0.035                       |
| Two-stage, without currency habits          | 0.773 ± 0.022 | 0.796 ± 0.027 | 0.686 ± 0.037                       |

## IBM AML, 60/20/20 split of the AML paper: recall

| model                                       | validation    | test          | test, without days after the 10th   |
|:--------------------------------------------|:--------------|:--------------|:------------------------------------|
| Graph features of the main experiments      | 0.458 ± 0.021 | 0.486 ± 0.023 | 0.401 ± 0.021                       |
| + time windows, ACH activity, flow patterns | 0.553 ± 0.014 | 0.650 ± 0.013 | 0.514 ± 0.013                       |
| + risk of earlier transactions (two-stage)  | 0.558 ± 0.001 | 0.672 ± 0.005 | 0.523 ± 0.005                       |
| Time windows etc., without currency habits  | 0.502 ± 0.016 | 0.621 ± 0.016 | 0.482 ± 0.018                       |
| Two-stage, without currency habits          | 0.523 ± 0.005 | 0.655 ± 0.005 | 0.502 ± 0.008                       |

## IBM AML, 60/20/20 split of the AML paper: pr_auc

| model                                       | validation    | test          | test, without days after the 10th   |
|:--------------------------------------------|:--------------|:--------------|:------------------------------------|
| Graph features of the main experiments      | 0.524 ± 0.006 | 0.566 ± 0.010 | 0.414 ± 0.009                       |
| + time windows, ACH activity, flow patterns | 0.649 ± 0.005 | 0.756 ± 0.003 | 0.616 ± 0.003                       |
| + risk of earlier transactions (two-stage)  | 0.657 ± 0.005 | 0.769 ± 0.005 | 0.625 ± 0.006                       |
| Time windows etc., without currency habits  | 0.601 ± 0.006 | 0.724 ± 0.003 | 0.567 ± 0.005                       |
| Two-stage, without currency habits          | 0.612 ± 0.003 | 0.739 ± 0.002 | 0.582 ± 0.003                       |

## IBM AML, 60/20/20 split of the AML paper: f1 of averaged models

| model                                 |   test |   test, without days after the 10th |   validation |
|:--------------------------------------|-------:|------------------------------------:|-------------:|
| first, mean of 5 models               |  0.576 |                               0.469 |        0.553 |
| risk, mean of 5 models                |  0.772 |                               0.654 |        0.689 |
| risk_no_currency, mean of 5 models    |  0.727 |                               0.59  |        0.643 |
| windows, mean of 5 models             |  0.75  |                               0.644 |        0.679 |
| windows_no_currency, mean of 5 models |  0.711 |                               0.579 |        0.622 |

## IBM AML LI-Small, same protocol and settings: f1

| model                                       | validation    | test          | test, without days after the 10th   |
|:--------------------------------------------|:--------------|:--------------|:------------------------------------|
| Graph features of the main experiments      | 0.269 ± 0.009 | 0.227 ± 0.008 | 0.169 ± 0.007                       |
| + time windows, ACH activity, flow patterns | 0.356 ± 0.014 | 0.407 ± 0.012 | 0.302 ± 0.009                       |
| + risk of earlier transactions (two-stage)  | 0.361 ± 0.008 | 0.418 ± 0.006 | 0.301 ± 0.004                       |
| Time windows etc., without currency habits  | 0.317 ± 0.007 | 0.368 ± 0.008 | 0.273 ± 0.007                       |
| Two-stage, without currency habits          | 0.330 ± 0.006 | 0.386 ± 0.023 | 0.279 ± 0.015                       |

## IBM AML LI-Small, same protocol and settings: precision

| model                                       | validation    | test          | test, without days after the 10th   |
|:--------------------------------------------|:--------------|:--------------|:------------------------------------|
| Graph features of the main experiments      | 0.387 ± 0.051 | 0.230 ± 0.033 | 0.166 ± 0.025                       |
| + time windows, ACH activity, flow patterns | 0.742 ± 0.058 | 0.695 ± 0.072 | 0.592 ± 0.082                       |
| + risk of earlier transactions (two-stage)  | 0.757 ± 0.043 | 0.675 ± 0.048 | 0.566 ± 0.058                       |
| Time windows etc., without currency habits  | 0.469 ± 0.026 | 0.451 ± 0.036 | 0.344 ± 0.032                       |
| Two-stage, without currency habits          | 0.617 ± 0.125 | 0.571 ± 0.143 | 0.456 ± 0.138                       |

## IBM AML LI-Small, same protocol and settings: recall

| model                                       | validation    | test          | test, without days after the 10th   |
|:--------------------------------------------|:--------------|:--------------|:------------------------------------|
| Graph features of the main experiments      | 0.208 ± 0.011 | 0.229 ± 0.018 | 0.177 ± 0.015                       |
| + time windows, ACH activity, flow patterns | 0.235 ± 0.010 | 0.289 ± 0.014 | 0.204 ± 0.010                       |
| + risk of earlier transactions (two-stage)  | 0.237 ± 0.004 | 0.303 ± 0.006 | 0.206 ± 0.004                       |
| Time windows etc., without currency habits  | 0.239 ± 0.009 | 0.311 ± 0.010 | 0.228 ± 0.010                       |
| Two-stage, without currency habits          | 0.230 ± 0.019 | 0.301 ± 0.022 | 0.210 ± 0.022                       |

## IBM AML LI-Small, same protocol and settings: pr_auc

| model                                       | validation    | test          | test, without days after the 10th   |
|:--------------------------------------------|:--------------|:--------------|:------------------------------------|
| Graph features of the main experiments      | 0.218 ± 0.007 | 0.162 ± 0.012 | 0.111 ± 0.009                       |
| + time windows, ACH activity, flow patterns | 0.315 ± 0.009 | 0.371 ± 0.010 | 0.267 ± 0.006                       |
| + risk of earlier transactions (two-stage)  | 0.317 ± 0.005 | 0.379 ± 0.002 | 0.269 ± 0.001                       |
| Time windows etc., without currency habits  | 0.285 ± 0.004 | 0.337 ± 0.004 | 0.240 ± 0.005                       |
| Two-stage, without currency habits          | 0.294 ± 0.002 | 0.356 ± 0.007 | 0.249 ± 0.006                       |

## Group features and graph network, HI-Small validation days only

| model                              | f1            | precision     | recall        | pr_auc        |
|:-----------------------------------|:--------------|:--------------|:--------------|:--------------|
| two-stage model                    | 0.684 ± 0.006 | 0.884 ± 0.024 | 0.558 ± 0.002 | 0.657 ± 0.006 |
| + group shape                      | 0.685 ± 0.007 | 0.883 ± 0.016 | 0.559 ± 0.007 | 0.657 ± 0.003 |
| + group risk                       | 0.684 ± 0.003 | 0.884 ± 0.019 | 0.558 ± 0.005 | 0.657 ± 0.000 |
| + group shape and risk             | 0.684 ± 0.006 | 0.868 ± 0.015 | 0.565 ± 0.007 | 0.656 ± 0.003 |
| graph network alone                | 0.584 ± 0.006 | 0.746 ± 0.047 | 0.480 ± 0.013 | 0.573 ± 0.007 |
| two-stage model, 20% graph network | 0.681 ± 0.004 | 0.892 ± 0.017 | 0.551 ± 0.003 | 0.654 ± 0.005 |
| two-stage model, 35% graph network | 0.676 ± 0.006 | 0.872 ± 0.032 | 0.551 ± 0.005 | 0.648 ± 0.005 |
| two-stage model, 50% graph network | 0.664 ± 0.008 | 0.869 ± 0.025 | 0.538 ± 0.001 | 0.640 ± 0.003 |

## Offline version, HI-Small validation days only (selection): f1

| model                                       | validation    |
|:--------------------------------------------|:--------------|
| Offline: later windows, patterns and groups | 0.682 ± 0.005 |
| + risk of earlier and later transactions    | 0.699 ± 0.001 |
| + second round of risk                      | 0.691 ± 0.006 |

## Offline version, HI-Small validation days only (selection): precision

| model                                       | validation    |
|:--------------------------------------------|:--------------|
| Offline: later windows, patterns and groups | 0.888 ± 0.011 |
| + risk of earlier and later transactions    | 0.882 ± 0.007 |
| + second round of risk                      | 0.875 ± 0.026 |

## Offline version, HI-Small validation days only (selection): recall

| model                                       | validation    |
|:--------------------------------------------|:--------------|
| Offline: later windows, patterns and groups | 0.553 ± 0.002 |
| + risk of earlier and later transactions    | 0.579 ± 0.001 |
| + second round of risk                      | 0.571 ± 0.007 |

## Offline version, HI-Small validation days only (selection): pr_auc

| model                                       | validation    |
|:--------------------------------------------|:--------------|
| Offline: later windows, patterns and groups | 0.661 ± 0.002 |
| + risk of earlier and later transactions    | 0.671 ± 0.005 |
| + second round of risk                      | 0.664 ± 0.007 |

## Offline version, HI-Small: f1

| model                                    | validation    | test          | test, without days after the 10th   |
|:-----------------------------------------|:--------------|:--------------|:------------------------------------|
| + risk of earlier and later transactions | 0.699 ± 0.001 | 0.791 ± 0.003 | 0.681 ± 0.003                       |

## Offline version, HI-Small: precision

| model                                    | validation    | test          | test, without days after the 10th   |
|:-----------------------------------------|:--------------|:--------------|:------------------------------------|
| + risk of earlier and later transactions | 0.881 ± 0.007 | 0.894 ± 0.010 | 0.865 ± 0.016                       |

## Offline version, HI-Small: recall

| model                                    | validation    | test          | test, without days after the 10th   |
|:-----------------------------------------|:--------------|:--------------|:------------------------------------|
| + risk of earlier and later transactions | 0.579 ± 0.002 | 0.709 ± 0.004 | 0.562 ± 0.003                       |

## Offline version, HI-Small: pr_auc

| model                                    | validation    | test          | test, without days after the 10th   |
|:-----------------------------------------|:--------------|:--------------|:------------------------------------|
| + risk of earlier and later transactions | 0.668 ± 0.006 | 0.786 ± 0.004 | 0.650 ± 0.002                       |

## Offline version, LI-Small: f1

| model                                    | validation    | test          | test, without days after the 10th   |
|:-----------------------------------------|:--------------|:--------------|:------------------------------------|
| + risk of earlier and later transactions | 0.360 ± 0.005 | 0.456 ± 0.004 | 0.336 ± 0.005                       |

## Offline version, LI-Small: precision

| model                                    | validation    | test          | test, without days after the 10th   |
|:-----------------------------------------|:--------------|:--------------|:------------------------------------|
| + risk of earlier and later transactions | 0.753 ± 0.075 | 0.761 ± 0.052 | 0.680 ± 0.067                       |

## Offline version, LI-Small: recall

| model                                    | validation    | test          | test, without days after the 10th   |
|:-----------------------------------------|:--------------|:--------------|:------------------------------------|
| + risk of earlier and later transactions | 0.238 ± 0.010 | 0.326 ± 0.009 | 0.224 ± 0.010                       |

## Offline version, LI-Small: pr_auc

| model                                    | validation    | test          | test, without days after the 10th   |
|:-----------------------------------------|:--------------|:--------------|:------------------------------------|
| + risk of earlier and later transactions | 0.320 ± 0.005 | 0.412 ± 0.004 | 0.299 ± 0.006                       |

## Currency rule and its controls on four versions of IBM AML

| data      | rule                               | part                   |   flagged |   hits |   laundering |   precision |   recall |    f1 | precision, 95% interval   | f1, 95% interval   |
|:----------|:-----------------------------------|:-----------------------|----------:|-------:|-------------:|------------:|---------:|------:|:--------------------------|:-------------------|
| HI-Small  | ACH, paid before, new currency     | train                  |      1067 |    601 |         2298 |       0.563 |    0.262 | 0.357 | 0.531 to 0.595            | 0.313 to 0.396     |
| HI-Small  | ACH, paid before, new currency     | validation             |       381 |    348 |         1082 |       0.913 |    0.322 | 0.476 | 0.890 to 0.938            | 0.423 to 0.524     |
| HI-Small  | ACH, paid before, new currency     | test                   |       673 |    606 |         1797 |       0.9   |    0.337 | 0.491 | 0.879 to 0.920            | 0.456 to 0.529     |
| HI-Small  | ACH, paid before, new currency     | test, without the tail |       357 |    329 |         1142 |       0.922 |    0.288 | 0.439 | 0.896 to 0.947            | 0.391 to 0.483     |
| HI-Small  | ACH                                | train                  |    338674 |   1906 |         2298 |       0.006 |    0.829 | 0.011 |                           |                    |
| HI-Small  | ACH                                | validation             |    122899 |    924 |         1082 |       0.008 |    0.854 | 0.015 |                           |                    |
| HI-Small  | ACH                                | test                   |    139220 |   1653 |         1797 |       0.012 |    0.92  | 0.023 |                           |                    |
| HI-Small  | ACH                                | test, without the tail |    138112 |    998 |         1142 |       0.007 |    0.874 | 0.014 |                           |                    |
| HI-Small  | ACH, paid before                   | train                  |    295751 |   1737 |         2298 |       0.006 |    0.756 | 0.012 |                           |                    |
| HI-Small  | ACH, paid before                   | validation             |    120930 |    874 |         1082 |       0.007 |    0.808 | 0.014 |                           |                    |
| HI-Small  | ACH, paid before                   | test                   |    137173 |   1581 |         1797 |       0.012 |    0.88  | 0.023 |                           |                    |
| HI-Small  | ACH, paid before                   | test, without the tail |    136116 |    952 |         1142 |       0.007 |    0.834 | 0.014 |                           |                    |
| HI-Small  | ACH, paid before, known currency   | train                  |    294684 |   1136 |         2298 |       0.004 |    0.494 | 0.008 |                           |                    |
| HI-Small  | ACH, paid before, known currency   | validation             |    120549 |    526 |         1082 |       0.004 |    0.486 | 0.009 |                           |                    |
| HI-Small  | ACH, paid before, known currency   | test                   |    136500 |    975 |         1797 |       0.007 |    0.543 | 0.014 |                           |                    |
| HI-Small  | ACH, paid before, known currency   | test, without the tail |    135759 |    623 |         1142 |       0.005 |    0.546 | 0.009 |                           |                    |
| HI-Small  | not ACH, paid before, new currency | train                  |      5034 |      0 |         2298 |       0     |    0     | 0     |                           |                    |
| HI-Small  | not ACH, paid before, new currency | validation             |       268 |      0 |         1082 |       0     |    0     | 0     |                           |                    |
| HI-Small  | not ACH, paid before, new currency | test                   |       296 |      0 |         1797 |       0     |    0     | 0     |                           |                    |
| HI-Small  | not ACH, paid before, new currency | test, without the tail |       296 |      0 |         1142 |       0     |    0     | 0     |                           |                    |
| LI-Small  | ACH, paid before, new currency     | train                  |       793 |    190 |         1813 |       0.24  |    0.105 | 0.146 | 0.210 to 0.271            | 0.119 to 0.175     |
| LI-Small  | ACH, paid before, new currency     | validation             |        93 |     85 |          827 |       0.914 |    0.103 | 0.185 | 0.859 to 0.965            | 0.141 to 0.231     |
| LI-Small  | ACH, paid before, new currency     | test                   |       143 |    126 |          925 |       0.881 |    0.136 | 0.236 | 0.836 to 0.931            | 0.186 to 0.286     |
| LI-Small  | ACH, paid before, new currency     | test, without the tail |        90 |     81 |          791 |       0.9   |    0.102 | 0.184 | 0.846 to 0.961            | 0.138 to 0.234     |
| LI-Small  | ACH                                | train                  |    448882 |   1281 |         1813 |       0.003 |    0.707 | 0.006 |                           |                    |
| LI-Small  | ACH                                | validation             |    164192 |    610 |          827 |       0.004 |    0.738 | 0.007 |                           |                    |
| LI-Small  | ACH                                | test                   |    183506 |    720 |          925 |       0.004 |    0.778 | 0.008 |                           |                    |
| LI-Small  | ACH                                | test, without the tail |    183283 |    586 |          791 |       0.003 |    0.741 | 0.006 |                           |                    |
| LI-Small  | ACH, paid before                   | train                  |    391546 |   1154 |         1813 |       0.003 |    0.637 | 0.006 |                           |                    |
| LI-Small  | ACH, paid before                   | validation             |    161467 |    578 |          827 |       0.004 |    0.699 | 0.007 |                           |                    |
| LI-Small  | ACH, paid before                   | test                   |    180864 |    691 |          925 |       0.004 |    0.747 | 0.008 |                           |                    |
| LI-Small  | ACH, paid before                   | test, without the tail |    180641 |    557 |          791 |       0.003 |    0.704 | 0.006 |                           |                    |
| LI-Small  | ACH, paid before, known currency   | train                  |    390753 |    964 |         1813 |       0.002 |    0.532 | 0.005 |                           |                    |
| LI-Small  | ACH, paid before, known currency   | validation             |    161374 |    493 |          827 |       0.003 |    0.596 | 0.006 |                           |                    |
| LI-Small  | ACH, paid before, known currency   | test                   |    180721 |    565 |          925 |       0.003 |    0.611 | 0.006 |                           |                    |
| LI-Small  | ACH, paid before, known currency   | test, without the tail |    180551 |    476 |          791 |       0.003 |    0.602 | 0.005 |                           |                    |
| LI-Small  | not ACH, paid before, new currency | train                  |      6672 |      0 |         1813 |       0     |    0     | 0     |                           |                    |
| LI-Small  | not ACH, paid before, new currency | validation             |       365 |      0 |          827 |       0     |    0     | 0     |                           |                    |
| LI-Small  | not ACH, paid before, new currency | test                   |       365 |      0 |          925 |       0     |    0     | 0     |                           |                    |
| LI-Small  | not ACH, paid before, new currency | test, without the tail |       365 |      0 |          791 |       0     |    0     | 0     |                           |                    |
| HI-Medium | ACH, paid before, new currency     | train                  |      6019 |   3902 |        15536 |       0.648 |    0.251 | 0.362 | 0.638 to 0.661            | 0.325 to 0.395     |
| HI-Medium | ACH, paid before, new currency     | validation             |      2955 |   2669 |         9052 |       0.903 |    0.295 | 0.445 | 0.894 to 0.912            | 0.409 to 0.472     |
| HI-Medium | ACH, paid before, new currency     | test                   |      4076 |   3635 |        10642 |       0.892 |    0.342 | 0.494 | 0.883 to 0.901            | 0.464 to 0.519     |
| HI-Medium | ACH, paid before, new currency     | test, without the tail |      2087 |   1883 |         6558 |       0.902 |    0.287 | 0.436 | 0.890 to 0.914            | 0.393 to 0.474     |
| HI-Medium | ACH                                | train                  |   2229847 |  12985 |        15536 |       0.006 |    0.836 | 0.012 |                           |                    |
| HI-Medium | ACH                                | validation             |    809897 |   8098 |         9052 |       0.01  |    0.895 | 0.02  |                           |                    |
| HI-Medium | ACH                                | test                   |    828660 |   9663 |        10642 |       0.012 |    0.908 | 0.023 |                           |                    |
| HI-Medium | ACH                                | test, without the tail |    821674 |   5580 |         6558 |       0.007 |    0.851 | 0.013 |                           |                    |
| HI-Medium | ACH, paid before                   | train                  |   2045097 |  12173 |        15536 |       0.006 |    0.784 | 0.012 |                           |                    |
| HI-Medium | ACH, paid before                   | validation             |    796588 |   7799 |         9052 |       0.01  |    0.862 | 0.019 |                           |                    |
| HI-Medium | ACH, paid before                   | test                   |    821180 |   9414 |        10642 |       0.011 |    0.885 | 0.023 |                           |                    |
| HI-Medium | ACH, paid before                   | test, without the tail |    814332 |   5402 |         6558 |       0.007 |    0.824 | 0.013 |                           |                    |
| HI-Medium | ACH, paid before, known currency   | train                  |   2039078 |   8271 |        15536 |       0.004 |    0.532 | 0.008 |                           |                    |
| HI-Medium | ACH, paid before, known currency   | validation             |    793633 |   5130 |         9052 |       0.006 |    0.567 | 0.013 |                           |                    |
| HI-Medium | ACH, paid before, known currency   | test                   |    817104 |   5779 |        10642 |       0.007 |    0.543 | 0.014 |                           |                    |
| HI-Medium | ACH, paid before, known currency   | test, without the tail |    812245 |   3519 |         6558 |       0.004 |    0.537 | 0.009 |                           |                    |
| HI-Medium | not ACH, paid before, new currency | train                  |     21768 |      0 |        15536 |       0     |    0     | 0     |                           |                    |
| HI-Medium | not ACH, paid before, new currency | validation             |      2736 |      0 |         9052 |       0     |    0     | 0     |                           |                    |
| HI-Medium | not ACH, paid before, new currency | test                   |      1136 |      0 |        10642 |       0     |    0     | 0     |                           |                    |
| HI-Medium | not ACH, paid before, new currency | test, without the tail |      1136 |      0 |         6558 |       0     |    0     | 0     |                           |                    |
| LI-Medium | ACH, paid before, new currency     | train                  |      2366 |    607 |         8137 |       0.257 |    0.075 | 0.116 | 0.237 to 0.276            | 0.092 to 0.138     |
| LI-Medium | ACH, paid before, new currency     | validation             |       495 |    441 |         4121 |       0.891 |    0.107 | 0.191 | 0.867 to 0.917            | 0.159 to 0.225     |
| LI-Medium | ACH, paid before, new currency     | test                   |       799 |    703 |         3783 |       0.88  |    0.186 | 0.307 | 0.858 to 0.900            | 0.256 to 0.360     |
| LI-Medium | ACH, paid before, new currency     | test, without the tail |       394 |    353 |         3012 |       0.896 |    0.117 | 0.207 | 0.867 to 0.923            | 0.164 to 0.262     |
| LI-Medium | ACH                                | train                  |   2184221 |   5634 |         8137 |       0.003 |    0.692 | 0.005 |                           |                    |
| LI-Medium | ACH                                | validation             |    789957 |   3181 |         4121 |       0.004 |    0.772 | 0.008 |                           |                    |
| LI-Medium | ACH                                | test                   |    799288 |   2864 |         3783 |       0.004 |    0.757 | 0.007 |                           |                    |
| LI-Medium | ACH                                | test, without the tail |    797918 |   2093 |         3012 |       0.003 |    0.695 | 0.005 |                           |                    |
| LI-Medium | ACH, paid before                   | train                  |   2004210 |   5148 |         8137 |       0.003 |    0.633 | 0.005 |                           |                    |
| LI-Medium | ACH, paid before                   | validation             |    777088 |   3009 |         4121 |       0.004 |    0.73  | 0.008 |                           |                    |
| LI-Medium | ACH, paid before                   | test                   |    792532 |   2752 |         3783 |       0.003 |    0.727 | 0.007 |                           |                    |
| LI-Medium | ACH, paid before                   | test, without the tail |    791214 |   2006 |         3012 |       0.003 |    0.666 | 0.005 |                           |                    |
| LI-Medium | ACH, paid before, known currency   | train                  |   2001844 |   4541 |         8137 |       0.002 |    0.558 | 0.005 |                           |                    |
| LI-Medium | ACH, paid before, known currency   | validation             |    776593 |   2568 |         4121 |       0.003 |    0.623 | 0.007 |                           |                    |
| LI-Medium | ACH, paid before, known currency   | test                   |    791733 |   2049 |         3783 |       0.003 |    0.542 | 0.005 |                           |                    |
| LI-Medium | ACH, paid before, known currency   | test, without the tail |    790820 |   1653 |         3012 |       0.002 |    0.549 | 0.004 |                           |                    |
| LI-Medium | not ACH, paid before, new currency | train                  |     21072 |      0 |         8137 |       0     |    0     | 0     |                           |                    |
| LI-Medium | not ACH, paid before, new currency | validation             |      2644 |      0 |         4121 |       0     |    0     | 0     |                           |                    |
| LI-Medium | not ACH, paid before, new currency | test                   |      1044 |      0 |         3783 |       0     |    0     | 0     |                           |                    |
| LI-Medium | not ACH, paid before, new currency | test, without the tail |      1044 |      0 |         3012 |       0     |    0     | 0     |                           |                    |

## ExSTraQt with and without currency, HI-Small test

| columns     |   n_columns | f1            | precision     | recall        | recall, caught by the rule   | recall, the rest   |   seeds |
|:------------|------------:|:--------------|:--------------|:--------------|:-----------------------------|:-------------------|--------:|
| full        |         793 | 0.793 ± 0.002 | 0.900 ± 0.007 | 0.709 ± 0.001 | 0.991 ± 0.003                | 0.566 ± 0.003      |       5 |
| no anomaly  |         787 | 0.792 ± 0.002 | 0.892 ± 0.007 | 0.712 ± 0.002 | 0.996 ± 0.002                | 0.567 ± 0.004      |       5 |
| no currency |         641 | 0.754 ± 0.009 | 0.807 ± 0.024 | 0.708 ± 0.004 | 0.953 ± 0.008                | 0.584 ± 0.004      |       5 |
