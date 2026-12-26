# Graph-Based Fraud Detection

When labels are scarce, or a laundering pattern has never been seen before, do graph and
autoencoder signals add anything to a strong gradient-boosting baseline?

**Status: work in progress.** The IBM experiments are complete (`results/tables.md`). The first
IEEE-CIS results were withdrawn: rows with a missing address or card age were merged into one
account. That is fixed and tested, and the experiments are being rerun.

## Data
[IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml),
HI-Small (CDLA-Sharing-1.0; [Altman et al., 2023](https://arxiv.org/abs/2306.16424)). It is
**fully synthetic**. The data is not redistributed here.

Days 11-18 are removed: they hold about 1,100 transactions of which more than half are
laundering, against about 0.1% before, so keeping them would inflate every score.

| Split | Days (Sept 2022) | Transactions | Laundering |
|---|---|---|---|
| History only | 1 | - | - |
| Train | 2-6 | 2,134,000 | 2,208 |
| Validation | 7-8 | 965,521 | 1,036 |
| Test | 9-10 | 862,788 | 956 |

Every feature of a transaction uses strictly earlier transactions only.

### Second data set: real payments
[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (Vesta):
590,540 real card payments over 183 days, 3.5% fraud. It has no account id, so accounts are
approximated by card, billing address and the card's first day. The competition rules must be
accepted on Kaggle before downloading. Days 1-30 are history only, 31-120 train, 121-150
validation, 151-183 test. The two data sets describe different crimes, so only the ranking
of models is compared, not the scores.

## Run
```bash
pip install -r requirements.txt
kaggle datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f HI-Small_Trans.csv -p data/ibm
kaggle datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f HI-Small_Patterns.txt -p data/ibm
python -m pytest -q
python -m scripts.prepare
python -m scripts.run main
python -m scripts.run_ieee          # needs data/ieee/train_transaction.csv and train_identity.csv
python -m scripts.report
```
Unzip the downloads if Kaggle delivers them as `.zip`. A CPU with 16 GB of memory is enough.
