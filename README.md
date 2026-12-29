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
- **Benchmark:** with stronger past-only features the same boosting model reaches a test F1 of
  0.763 ± 0.006 on the split of the AML paper, which reports 0.632. Part of this comes from a
  probable simulator shortcut; without it the score is 0.718 ± 0.009. With the same settings the
  model scores 0.418 ± 0.006 on a second data set, LI-Small, where the AML paper's best is 0.273.
- **Group features and a graph attention network added nothing** to that model on validation days.
- **A simulator shortcut:** one rule without learning, on currency and payment type, has a precision
  of 0.88 to 0.90 on all four versions of the IBM data tested, so scores on it need care.
- **A published model uses currency but does not depend on it:** retrained without currency,
  ExSTraQt falls from 0.793 to 0.754 F1 on HI-Small and still finds 95% of what the rule catches.
- **Offline version:** if transactions may also see later ones, as in ExSTraQt, the test F1 is
  0.791 ± 0.003 on HI-Small (ExSTraQt: 0.789 ± 0.002, a tie) and 0.456 ± 0.004 on LI-Small
  (0.427 ± 0.004). It can review past payments but not stop one, so it is a side experiment.

Scores are PR-AUC unless F1 is named, mean ± standard deviation over seeds. They come from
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

### 4. Benchmark against published results (IBM AML HI-Small)
This follows the protocol of [Altman et al. (2023)](https://arxiv.org/abs/2306.16424): the first 60%
of transactions for training, the next 20% for validation, the last 20% for testing, and the F1 of
the laundering class. Our rows are means over five seeds.

| Model | Test F1 |
|---|---|
| GIN (Altman et al.) | 0.287 ± 0.011 |
| Our graph features from section 1 | 0.559 ± 0.009 |
| PNA (Altman et al.) | 0.568 ± 0.024 |
| XGBoost + graph feature preprocessor (Altman et al.) | 0.632 ± 0.002 |
| Multi-PNA+EU ([Egressy et al., 2024](https://arxiv.org/abs/2306.11586)) | 0.682 ± 0.027 |
| **Ours, two-stage, without currency habits** | **0.718 ± 0.009** |
| **Ours, two-stage** | **0.763 ± 0.006** |
| ExSTraQt ([Tariq and Hassani, 2026](https://arxiv.org/abs/2604.02899)) | 0.789 ± 0.002 |

ExSTraQt solves an easier, offline task: in its public code the graph features of a transaction
are built from the whole data part it belongs to, including later transactions. Our features see
only earlier ones, as they would at the moment of payment.

The published scores are copied from the papers, not rerun. FraudGT is left out because it uses
different split ratios (0.764 ± 0.015, as quoted by Tariq and Hassani).

**What changed.** The classifier is still XGBoost. The features now cover the last 6 hours, 1 day
and 2 days of both accounts, their ACH transfers separately, repeated amounts, and fan,
scatter-gather, bipartite and cycle counts. A second stage adds the risk score that a first model
gave to the accounts' earlier transactions. Everything uses strictly earlier transactions.

**A probable shortcut in the simulator.** One rule without any learning, "an ACH payment by an
account that has paid before, but never in this currency", has a test precision of 0.900 and an F1
of 0.491, above the published GIN. Real customers are unlikely to be this regular. Without any
feature about an account's earlier currencies the model still reaches 0.718. High scores on this
data should be read with this in mind, and other methods may use the same signal.

**The last days are easy.** The test part includes 1,108 transactions after 10 September, 59% of
them laundering. Without them the F1 is 0.644 ± 0.009 (0.580 ± 0.010 without currency habits).
These two values are not comparable with the published ones.

**How the test part was used.** Features and settings were chosen on the validation part and
committed before the new model was scored on the test part. Earlier models had been scored on it
before. The currency ablation was designed after the test scores were known.

### 5. Do group features or a graph network add more?
Both were tried on top of the two-stage model, on HI-Small validation days only (three seeds), and
still using strictly earlier transactions. Neither helped, so the model of section 4 is unchanged
and the test part was not scored again.

| Model | Validation F1 | Validation PR-AUC |
|---|---|---|
| **Two-stage model** | **0.684 ± 0.006** | **0.657 ± 0.006** |
| + shape, money flow and first-stage risk of the group two steps around both accounts | 0.684 ± 0.006 | 0.656 ± 0.003 |
| Graph attention network on earlier transactions, alone | 0.584 ± 0.006 | 0.573 ± 0.007 |
| Two-stage model blended with 20% of the graph network | 0.681 ± 0.004 | 0.654 ± 0.005 |

**Why there is little left to gain.** The two-stage model finds 87% of the validation laundering
that belongs to a named pattern, and 98% once the two accounts have four or more earlier laundering
transactions. It finds under 1% of the 36% that belongs to no pattern. A model that caught every
pattern transaction and nothing else would reach an F1 of 0.780 (`results/missed.json`).

### 6. Does the model hold on a second data set (LI-Small)?
LI-Small has a lower share of laundering (3,565 of 6.9 million transactions). It was first opened
after all features and settings were fixed. Its training and validation parts were used only to fit
the model, stop training and set the threshold, and its test part was scored once per model (five
seeds).

| Model | Test F1 |
|---|---|
| Our graph features from section 1 | 0.227 ± 0.008 |
| XGBoost + graph feature preprocessor (Altman et al.) | 0.273 ± 0.003 |
| Graph feature preprocessor, best version ([Blanuša et al., 2024](https://arxiv.org/abs/2402.08593)) | 0.283 ± 0.008 |
| MultiGNN, best version (Egressy et al.) | 0.331 ± 0.026 |
| **Ours, two-stage, without currency habits** | **0.386 ± 0.023** |
| **Ours, two-stage** | **0.418 ± 0.006** |
| ExSTraQt (offline) | 0.427 ± 0.004 |

Published scores are as quoted in Table 2 of [Tariq and Hassani (2026)](https://arxiv.org/abs/2604.02899),
except that of Altman et al., which is from their own Table 2.
The order of the models is the same as on HI-Small. Here too the last days are easier: without the
223 test transactions after 10 September, the two-stage model scores 0.301 ± 0.004.

### 7. Offline version: what if later transactions are visible?
ExSTraQt builds its features from the whole data part, so comparing it with a past-only model is
not like for like. This version of the two-stage model may look both ways: time windows, flow
patterns, groups and first-stage risk are also computed over later transactions. Each part
(training, validation, test) sees nothing after its own end, and labels outside training are never
used as features. **It is not usable at the moment of payment;** the model of section 4 stays the
main one.

The version was chosen on HI-Small validation days (three seeds) and committed before it was scored
on a test part:

| Model | Validation F1 | Validation PR-AUC |
|---|---|---|
| Past-only two-stage model | 0.684 ± 0.006 | 0.657 ± 0.006 |
| Offline: later windows, patterns and groups | 0.682 ± 0.005 | 0.661 ± 0.002 |
| **+ risk of earlier and later transactions** | **0.699 ± 0.001** | **0.671 ± 0.005** |
| + second round of risk | 0.691 ± 0.006 | 0.664 ± 0.007 |

| Test F1 (five seeds) | HI-Small | LI-Small |
|---|---|---|
| Ours, past only | 0.763 ± 0.006 | 0.418 ± 0.006 |
| ExSTraQt (offline) | 0.789 ± 0.002 | 0.427 ± 0.004 |
| **Ours, offline** | **0.791 ± 0.003** | **0.456 ± 0.004** |
| Ours, offline, without days after 10 September | 0.681 ± 0.003 | 0.336 ± 0.005 |

- On HI-Small the two offline methods are level: the difference is smaller than the spread.
- On LI-Small ours is ahead. On its validation days, however, the offline version is no better than
  the past-only one (0.360 ± 0.005 against 0.361 ± 0.008), so the size of this gain is uncertain.
- Seeing later transactions raised the test F1 in all five seeds on both data sets.
- ExSTraQt was not rerun: the comparison uses its published scores. Both test parts had been scored
  before by the past-only models. The currency shortcut of section 4 was not removed here.

### 8. The currency shortcut is in every version tested
Section 4 found that one rule without learning catches much of the laundering on HI-Small: *an ACH
payment by an account that has paid before, but never in this currency*. The rule and its controls
were committed before the two Medium versions were downloaded, and nothing was changed afterwards.
LI-Small had been used in section 6, but the rule had not been scored on it.

| Test part (last 20%) | HI-Small | LI-Small | HI-Medium | LI-Medium |
|---|---|---|---|---|
| Laundering among all ACH payments | 0.012 | 0.004 | 0.012 | 0.004 |
| **Laundering among flagged payments (precision)** | **0.900** | **0.881** | **0.892** | **0.880** |
| Recall | 0.337 | 0.136 | 0.342 | 0.186 |
| **F1 of the rule** | **0.491** | **0.236** | **0.494** | **0.307** |
| 95% interval of the F1 (resampling payers) | 0.456 to 0.529 | 0.186 to 0.286 | 0.464 to 0.519 | 0.256 to 0.360 |
| F1 of GIN (Altman et al.) | 0.287 | 0.079 | 0.423 | 0.039 |
| F1 of XGBoost + graph feature preprocessor (Altman et al.) | 0.632 | 0.273 | 0.657 | 0.282 |

- **It replicates.** Precision is 0.88 to 0.90 on all four versions, and still 0.90 to 0.92 without
  the easy last days. On LI-Medium the rule alone is level with the best model that the AML paper
  trained on that version. On the training part precision is lower (0.24 to 0.65), because many
  accounts still have little history.
- **Both ingredients are needed.** ACH alone has a precision of about 0.01 or less, and a new
  currency outside ACH never marks laundering.
- **It only concerns the injected patterns.** On the Small versions every laundering payment of a
  named pattern is an ACH payment, and among payers with history 51% (HI) and 41% (LI) of them use a
  currency new to the payer. For laundering outside the patterns this is 0%, and for ordinary
  payments 0.1% (`results/shortcut_patterns.json`).

The likely reason is that the simulator writes its patterns without regard to the currencies an
account normally uses. This is an inference from the data; the simulator's code was not examined.
In our own model, removing the signal costs 0.045 F1 on HI-Small and 0.032 on LI-Small (sections 4
and 6). Section 9 tests a published model.

### 9. Does a published model rely on the currency shortcut?
[ExSTraQt](https://arxiv.org/abs/2604.02899) was rebuilt on HI-Small from the
[authors' public code](https://github.com/mhaseebtariq/exstraqt) and trained with their parameters
and five seeds on three sets of columns. The anomaly scores contain currency information and have
to go as well, so the control removes only them. The sets, and what would count as reliance, were
committed before any score: *recall falls much more on the laundering that the rule catches than on
the rest*.

| Test part, 5 seeds | Everything (793 columns) | Control: no anomaly scores (787) | No currency (641) |
|---|---|---|---|
| **F1** | **0.793 ± 0.002** | **0.792 ± 0.002** | **0.754 ± 0.009** |
| Precision | 0.900 ± 0.007 | 0.892 ± 0.007 | 0.807 ± 0.024 |
| Recall | 0.709 ± 0.001 | 0.712 ± 0.002 | 0.708 ± 0.004 |
| Recall, 606 payments that the rule catches | 0.991 ± 0.003 | 0.996 ± 0.002 | 0.953 ± 0.008 |
| Recall, the other 1,191 | 0.566 ± 0.003 | 0.567 ± 0.004 | 0.584 ± 0.004 |

- **The reproduction holds:** 0.793 ± 0.002 against 0.789 ± 0.002 in the paper.
- **No strong reliance.** Without currency the model still finds 95% of what the rule catches, so
  most of these payments can be recognised in other ways. Their recall falls by 0.043 and that of
  the rest does not fall: the expected direction, but far from a collapse.
- **Currency is still worth about 0.04 F1,** in every seed. The loss is in precision: false alarms
  roughly double while overall recall stays the same.

So the shortcut inflates this score somewhat but does not explain it. The 0.04 is not all shortcut
either, because currency can also be an honest signal. What was changed from the authors' code, and
a failed first attempt, are listed under Limitations.

## Method
| Part | What it does |
|---|---|
| Features | Transaction, then account history, then graph (degrees, pair history, PageRank and similar). All use strictly earlier transactions, except in section 7; tests compare them with brute force and check that changing the future does not change the past. |
| [XGBoost](https://arxiv.org/abs/1603.02754) | Baseline, early stopping on validation days |
| [GraphSAGE](https://arxiv.org/abs/1706.02216) | Own sparse PyTorch version on daily snapshots, classifying transactions |
| Autoencoder | Reconstruction error of the features, trained without labels |
| Graph autoencoder | Reconstruction error of edges and their features, inspired by DOMINANT (Ding et al., *Deep Anomaly Detection on Attributed Networks*, SDM 2019) |
| Fusion | XGBoost on graph features, anomaly errors and graph embeddings |
| Two-stage model | XGBoost on windowed and flow-pattern features plus first-stage risk (sections 4 to 6) |
| Offline version | The two-stage model with windows, patterns, groups and risk over later transactions as well (section 7) |
| Group features | Size, shape, money flow and risk of the transactions within two steps of both accounts, money trails, and risky groups that grow over time (section 5) |
| Graph attention network | Two attention layers in PyTorch; each transaction reads the latest earlier transactions of its two accounts (section 5) |

Settings were chosen on validation days only. In the scarce-label runs, validation labels are
equally scarce.

## Data
**[IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)**,
HI-Small, LI-Small in sections 6 to 8 (section 9 is HI-Small only), both Medium versions in section 8 (CDLA-Sharing-1.0; [Altman et al., 2023](https://arxiv.org/abs/2306.16424)). It is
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
- The stronger features of section 4 were not run on IEEE-CIS, with scarce labels or on unseen
  patterns, so sections 1 to 3 describe the first feature set only.
- Section 8 covers the Small and Medium versions, not the two Large ones, and its pattern breakdown
  was made after the scores were known.
- Section 9 covers one published model on one data set. To fit in 16 GB, the slow per-account
  features were rewritten and compared with the original on samples, tables are joined batch by
  batch, and empty cells are filled with a very low value, which takes from XGBoost the choice of
  where they go. The payment format "Bitcoin" stays and can hint at that currency.
- The first full run of section 9 used XGBoost 3.5.0 and scored 0.27 on the test part. The cause, a
  much lower starting score than in the authors' version 3.1.2, was found on validation days and
  3.1.2 was used from then on. The test part had therefore been scored once before.
- The offline version of section 7 needs later transactions, so its scores do not describe live use.
- Section 5 tried one graph network design with little tuning. It does not show that no graph
  network could help.
- On validation days, the two-stage model missed almost all laundering that belongs to none of
  the eight patterns, which is about a third of the cases.
- The account-overlap and per-day analyses were made after seeing the main results.

## Run
```bash
pip install -r requirements.txt
kaggle datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f HI-Small_Trans.csv -p data/ibm
kaggle datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f HI-Small_Patterns.txt -p data/ibm
kaggle datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f LI-Small_Trans.csv -p data/ibm
kaggle datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f LI-Small_Patterns.txt -p data/ibm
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
python -m scripts.benchmark --test  # section 4
python -m scripts.benchmark --test --no-currency
python -m scripts.currency_rule
python -m scripts.extensions        # section 5, validation days only
python -m scripts.missed
LI="--name LI-Small --cache cache/benchmark_li --out results/benchmark_li.jsonl"
python -m scripts.benchmark --test $LI                 # section 6
python -m scripts.benchmark --test --no-currency $LI
python -m scripts.offline --seeds 0 1 2 --out results/offline_selection.jsonl   # section 7
python -m scripts.offline --test --models "offline risk"
python -m scripts.offline --test --models "offline risk" --name LI-Small --benchmark cache/benchmark_li
python -m scripts.shortcut HI-Small LI-Small   # section 8
python -m scripts.shortcut HI-Medium LI-Medium --data data/ibm_md   # the same two *_Trans.csv files, 6 GB
python -m scripts.shortcut_patterns
python -m scripts.exstraqt_reliance --features <folder> --sets full   # section 9; then "no anomaly", "no currency"
python -m scripts.report            # tables and figures
```
Some scripts skip finished runs and others append to them, so delete the files in `results/` to
start again. Unzip the downloads
if Kaggle delivers them as `.zip`. Section 9 needs `xgboost==3.1.2` in a
separate environment and the feature tables built with the authors' code, which has no licence and is
not copied here. Everything ran on a 4-core CPU with 16 GB of memory: sections 1 to 8 in about
fifteen hours, the training of section 9 in about eight more; no GPU or paid service is needed.
