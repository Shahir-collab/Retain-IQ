# Retain-IQ: Predictive Telecom Churn & Retention ROI Strategy

An end-to-end, experiment-led customer churn prediction and retention economics project built on **100,000 telecom customer records** (`telecom/Client.csv` + `telecom/Record.csv`). Rather than stopping at churn classification, this project pairs a **calibrated LightGBM ranking model** with **fairness exclusions**, **3-arm Bonferroni pilot power sizing**, and **unit-economics break-even modeling**, plus an interactive **Streamlit ROI & Pilot Simulator**.

---

## Key Results (Locked Holdout Test Set, `n = 15,000`)

| Model | 5-Fold Train OOF AUC | Locked Test ROC-AUC | Test Avg Precision | Test Brier |
| :--- | :---: | :---: | :---: | :---: |
| DummyClassifier (stratified) | 0.5022 | 0.4952 | 0.4932 | 0.5047 |
| Logistic Regression (L2, C=0.1) | 0.6276 | 0.6263 | 0.6089 | 0.2379 |
| Random Forest (200 trees) | 0.6802 | 0.6830 | 0.6715 | 0.2252 |
| **LightGBM (400 trees, winsorised)** | **0.6911** | **0.6964** | **0.6878** | **0.2201** |

- **Probability Calibration**: Expected Calibration Error (**ECE = 0.0067**) across 10 uniform bins on unseen holdout customers.
- **Top-k Risk Concentration**:
  - **Top 10%** (`n = 1,500`): **80.47%** observed churn (**1.624x** lift), capturing **16.2%** of all churners.
  - **Top 20%** (`n = 3,000`): **74.37%** observed churn (**1.501x** lift), capturing **30.0%** of all churners (`$163,221/mo` revenue proxy).
- **Fairness & Governance**: **21 sensitive/proxy fields** (`ethnic`, `marital`, `income`, `area`, `adults`, `ownrent`, `creditcd`, etc.) are strictly excluded from campaign predictors (`96` operational/usage predictors retained).
- **Pilot & Economics Insight**:
  - **3-Arm Unequal-Allocation Bonferroni Pilot** (`alpha_adj = 0.025`, `80%` power, `1.5:1` control:treatment, `15%` attrition): **18,106 customers** total (`5,173` Arm A + `5,173` Arm B + `7,760` Control) to detect a `3 pp` MDE.
  - **Financial Viability Check**: Under upfront `$20` offer subsidies, `$25/mo` contribution, and `9`-month retention, a `3 pp` uplift yields **`-$88,888`** net contribution (**`10.64 pp` break-even uplift**). Retention campaigns must use low-cost/non-cash interventions or target high-margin Segment A/B customers.

---

## Visual Summary

![Model Comparison](outputs/model_comparison.png)

![Risk Deciles and Calibration](outputs/risk_deciles_calibration.png)

![Scenario Economics and Break-Even](outputs/economics_breakeven.png)

---

## Repository Structure

```text
retain-iq/
├── app.py                              # Interactive Streamlit Retention ROI & Pilot Simulator
├── src/
│   ├── train.py                        # Reproducible training, calibration & chart pipeline
│   └── economics.py                    # Shared Bonferroni pilot power & ROI calculations
├── outputs/                            # Generated metrics.json, holdout_scored.csv, & PNGs
├── telecom/                            # Raw dataset (Client.csv & Record.csv)
├── Company_A_GCI_World_2026_Colab_Executed.ipynb   # Full v2 analytical notebook
├── Company_A_Telecom_Churn_Analysis.ipynb          # Initial v1 exploratory notebook
├── tutorial.ipynb                                  # Starter reference notebook
├── Mohammed_Shahir_A_GCI_World_2026_Winter_Final_Assignment_Company_A.pdf  # 15-slide executive deck
├── requirements.txt
└── .gitignore
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the reproducible training & evaluation pipeline
```bash
python -m src.train --data-dir telecom --output-dir outputs
```

### 3. Launch the interactive Retention ROI & Pilot Simulator
```bash
streamlit run app.py
```
