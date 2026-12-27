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
