# Detecting Human-Error-Induced Cybersecurity Incidents

**A comparative proof-of-concept: supervised (Random Forest) vs unsupervised (Isolation Forest) machine learning**

Built for my MSc Information and Communication Technology dissertation at Anglia Ruskin University. The project compares how the two approaches detect risky user behaviour in the CERT Insider Threat Dataset r4.2, and presents the results in an interactive Streamlit dashboard.

## What it does

- Turns 854,859 login/logout events from 1,000 simulated employees into one behavioural profile per user
- Combines 8 behavioural features with 5 Big Five personality scores (13 features in total)
- Trains a **Random Forest** (supervised) and an **Isolation Forest** (unsupervised) on the same data
- Compares them side by side in charts and an interactive dashboard

## Results

| Metric | Random Forest (supervised) | Isolation Forest (unsupervised) |
|---|---|---|
| Accuracy | 99.33% | 91.60% |
| ROC-AUC | 1.00 | 0.89 |
| Threats caught | 29 of 31 | 61 of 103 |
| False alarms | 0 | 42 |
| Threats missed | 2 | 42 |
| Needs labels | Yes | No |

The Random Forest was scored on a held-out test set of 300 users. The Isolation Forest was scored on all 1,000 users, so the two are not a like-for-like comparison. See the limitations below.

## Quick start (dashboard only)

The processed dataset (`data/user_features_final.csv`) is included, so you can run the dashboard without downloading the raw CERT files.

```bash
git clone https://github.com/CuzzeeBaba/human-error-detection-poc.git
cd human-error-detection-poc
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run stage5_dashboard.py
```

The dashboard opens at http://localhost:8501.

## Rebuilding from the raw data

The raw CERT files are not in this repository because of their size (`http.csv` alone is about 14 GB).

1. Download CERT Insider Threat Dataset r4.2: https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247
2. Put `logon.csv` and `psychometric.csv` in the `data/` folder
3. Run the scripts in this order:

```bash
python stage1_feature_engineering.py
python identify_insiders.py
python stage2_supervised_model.py
python stage3_unsupervised_model.py
python stage4_comparison.py
streamlit run stage5_dashboard.py
```

## Project structure

```
.
├── stage1_explore.py               First look at the raw logon data
├── stage1_feature_engineering.py   Builds per-user behavioural features
├── identify_insiders.py            Merges personality scores and creates risk labels
├── stage2_supervised_model.py      Random Forest: training and evaluation
├── stage3_unsupervised_model.py    Isolation Forest: training and evaluation
├── stage4_comparison.py            Side-by-side comparison charts and table
├── stage5_dashboard.py             Streamlit dashboard
├── check_*.py                      Helper scripts used to inspect the dataset
├── requirements.txt
├── data/
│   └── user_features_final.csv     Processed, labelled dataset
└── models/                         Saved charts and results (CSV and PNG)
```

## Limitations

- **Labels are rule-based.** The CERT files I used did not include ground-truth labels. I created the "high-risk" label from low Conscientiousness combined with high Neuroticism, or a high after-hours login ratio. The models are trained on features that overlap with those rules, so the 99.33% supervised result is optimistic. The unsupervised result is the more meaningful one.
- **Not like for like.** The supervised model is scored on a 30% held-out split. The unsupervised model is scored on the full 1,000 users.
- **Logon data only.** The CERT email, device, file and web logs were not used.
- **Simulated data.** CERT r4.2 is a synthetic dataset, so results may not carry over to a real organisation.

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit

## Author

Franklin Iwuoha, MSc Information and Communication Technology, Anglia Ruskin University
