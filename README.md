# Graph-Based Fraud Detection

When labels are scarce, or a laundering pattern has never been seen before, do graph and
autoencoder signals add anything to a strong gradient-boosting baseline?

**Short answer**
- **Graph features: it depends on the data and on the split.** On synthetic bank transfers they
  raise PR-AUC from 0.278 to 0.451 on future days. On real card payments they look just as useful
  under a random split (0.422 to 0.545) but do not help at all on future days (0.191 to 0.170).
- **Autoencoder signals: no reliable gain,** even with 1% of the labels. The one hint of a benefit
  is on unseen laundering patterns (0.281 to 0.304), from only three seeds.
- **GraphSAGE did not beat hand-made graph features** in gradient boosting (0.284 against 0.451).

All scores are PR-AUC, mean ± standard deviation over seeds. They come from
[`results/tables.md`](results/tables.md), which is generated from the raw runs in `results/*.jsonl`.

## Results

### 1. Synthetic transfers (IBM AML), trained on the past, tested on the future
![PR-AUC of every model on IBM AML](results/figures/ibm_models.png)

| Model | 100% of labels | 10% | 1% |
|---|---|---|---|
| XGBoost: transaction only | 0.074 ± 0.001 | 0.048 ± 0.005 | 0.009 ± 0.006 |
| + account history | 0.278 ± 0.007 | 0.205 ± 0.016 | 0.027 ± 0.021 |
| **+ graph features** | **0.451 ± 0.010** | **0.316 ± 0.020** | 0.057 ± 0.037 |
| GraphSAGE | 0.284 ± 0.070 | 0.116 ± 0.010 | 0.042 ± 0.020 |
| XGBoost graph + anomaly errors | 0.459 ± 0.012 | 0.310 ± 0.027 | 0.056 ± 0.032 |
| Fusion: errors + embeddings | 0.449 ± 0.015 | 0.270 ± 0.031 | 0.050 ± 0.031 |

With 1% of the labels the spread over seeds is as large as the differences between most models.

### 2. A laundering pattern missing from training
![Effect of removing each pattern from training](results/figures/ibm_unseen.png)

Each of the eight patterns was removed from training in turn, and the model was scored on that
pattern alone. Averaged over patterns, XGBoost with graph features falls from 0.319 ± 0.013 to
0.281 ± 0.004, so most of its skill carries over. The fusion model reaches 0.304 ± 0.002 and was
ahead in all three seeds. The label-free models alone are close to useless (at most 0.003).

### 3. Real payments (IEEE-CIS): the split decides the conclusion
![PR-AUC on IEEE-CIS under three ways of splitting](results/figures/ieee_splits.png)

| Features | Random split | Random split, no shared accounts | Time split |
|---|---|---|---|
| Transaction only | 0.422 ± 0.008 | 0.283 ± 0.013 | **0.191 ± 0.007** |
| + account history | 0.453 ± 0.005 | 0.285 ± 0.015 | 0.187 ± 0.017 |
| + graph features | **0.545 ± 0.007** | **0.327 ± 0.021** | 0.170 ± 0.014 |

- A random split puts transactions of the same account in both training and test. Keeping accounts
  apart, over the same days, removes much of the score and about two thirds of the graph gain.
- What is left of the gain disappears when the model has to predict later months. The test sets
  differ, so the columns show how the ranking changes, not an exact breakdown.
- Fewer labels do not change this: with 10% and 1% of the labels, graph features still do not help.
- The payment company's own engineered columns are far stronger (0.523 ± 0.004), and adding our
  graph features to them does not help (0.513 ± 0.006).

This is one more example of how evaluation leakage can create an apparent advantage for a more
complex model, as described by [Kapoor and Narayanan (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/).

## Method
| Part | What it does |
|---|---|
| Features | Transaction, then account history, then graph (degrees, pair history, PageRank and similar). All use strictly earlier transactions; tests compare them with brute force and check that changing the future does not change the past. |
| [XGBoost](https://arxiv.org/abs/1603.02754) | Baseline, early stopping on validation days |
| [GraphSAGE](https://arxiv.org/abs/1706.02216) | Own sparse PyTorch version on daily snapshots, classifying transactions |
| Autoencoder | Reconstruction error of the features, trained without labels |
| Graph autoencoder | Reconstruction error of edges and their features, inspired by DOMINANT (Ding et al., *Deep Anomaly Detection on Attributed Networks*, SDM 2019) |
| Fusion | XGBoost on graph features, anomaly errors and graph embeddings |

Settings were chosen on validation days only. In the scarce-label runs, validation labels are
equally scarce.

## Data
**[IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)**,
HI-Small (CDLA-Sharing-1.0; [Altman et al., 2023](https://arxiv.org/abs/2306.16424)). It is
**fully synthetic**. Days 11-18 are removed: they hold about 1,100 transactions of which more than
half are laundering, against about 0.1% before, so keeping them would inflate every score.

| Split | Days (Sept 2022) | Transactions | Laundering |
|---|---|---|---|
| History only | 1 | - | - |
| Train | 2-6 | 2,134,000 | 2,208 |
| Validation | 7-8 | 965,521 | 1,036 |
| Test | 9-10 | 862,788 | 956 |

**[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)** (Vesta):
590,540 real card payments over 183 days, 3.5% fraud. It has no account id, so accounts are
approximated by card, billing address and the card's first day. Days 1-30 are history only, 31-120
train, 121-150 validation, 151-183 test.

The two data sets describe different crimes, so only the ranking of models is compared, not the
scores. Neither data set is redistributed here.

## Limitations
- The clearest graph gain is on simulated data and may not carry over to a real bank.
- IEEE-CIS accounts are approximate, and GraphSAGE and the graph autoencoder were not run on it.
  The result does not show that graphs are useless for card fraud in general.
- There is one test period per data set and the IBM one is two days long. The spread is over
  random seeds only, so it understates the real uncertainty.
- GraphSAGE is unstable: its test score ranges from 0.204 to 0.359 over five seeds (`results/runs.jsonl`). It was tuned
  with a small sweep on one seed. Its fall from validation to test is not special to it: XGBoost
  falls as well (0.533 to 0.451), and day 9 is the hardest day for both.
- The first IEEE-CIS runs merged all rows with a missing address or card age into one account.
  This was found through an outlying seed, fixed, tested, and all IEEE-CIS experiments were run
  again. The test period had therefore been scored once before; no setting was changed.
- The account-overlap and per-day analyses were made after seeing the main results.

## Run
```bash
pip install -r requirements.txt
kaggle datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f HI-Small_Trans.csv -p data/ibm
kaggle datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f HI-Small_Patterns.txt -p data/ibm
kaggle competitions download ieee-fraud-detection -f train_transaction.csv -p data/ieee   # accept the rules on Kaggle first
kaggle competitions download ieee-fraud-detection -f train_identity.csv -p data/ieee
python -m pytest -q
python -m scripts.prepare
python -m scripts.run main
python -m scripts.run labels
python -m scripts.run unseen --seeds 0 1 2
python -m scripts.run_ieee
python -m scripts.check_split       # account overlap on IEEE-CIS
python -m scripts.check_sage        # GraphSAGE day by day
python -m scripts.report            # tables and figures
```
Finished runs are skipped, so delete the files in `results/` to start again. Unzip the downloads
if Kaggle delivers them as `.zip`. Everything ran on a 4-core CPU with 16 GB of memory in about
five hours; no GPU or paid service is needed.
