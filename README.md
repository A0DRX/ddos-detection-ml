# DDoS Detection with Machine Learning

Graduation project (ICT, Tartous University): detecting DoS/DDoS attacks from network flow features, with a focus on how well models generalize to attacks they have not seen.

## Data
CIC-IDS2017 (Canadian Institute for Cybersecurity, UNB): https://www.unb.ca/cic/datasets/ids-2017.html

Copy used here: https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset

Put the 8 CSV files in `data/raw/`. The data is not stored in this repository.

## Setup (Windows PowerShell)
```
git clone https://github.com/A0DRX/ddos-detection-ml.git
cd ddos-detection-ml
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
mkdir results
```

## Run (in this order)
```
python src/to_parquet.py
python src/clean.py
python src/train_rf.py
python src/test_days.py
```

## Results (Random Forest, attack class)
| Experiment | Precision | Recall | F1 |
|---|---|---|---|
| Random 70/30 split (DoS + DDoS) | 0.9985 | 0.9988 | 0.9986 |
| Train Mon-Thu (DoS), test Friday (DDoS) | 0.9984 | 0.5039 | 0.6697 |
| Same, without `Destination Port` | 0.9919 | 0.1736 | 0.2954 |

**Takeaway:** near-perfect scores on a random split did not carry over to a different day with an unseen attack type.

**Limitations:** the day and the attack type change together in the cross-day test; one dataset and one model so far; the original CIC-IDS2017 files have known flow and labeling errors.

## Next steps
XGBoost and a PyTorch model, more diverse training attacks, testing on CIC-DDoS2019, a local lab environment and near real-time detection.

## Reference
Sharafaldin, Lashkari, Ghorbani. "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
