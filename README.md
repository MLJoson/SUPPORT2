# SUPPORT2 Clinical Outcomes: Leak-Free Mortality & Length-of-Stay Prediction

**CS4650 Capstone Project** — California State Polytechnic University, Pomona (Fall 2026)  

## Overview
Using **only Day-3 baseline chart information** from the **SUPPORT2** dataset (`9,105` critically ill patients across 5 U.S. medical centers; UCI ID `880`), this project predicts:
1. **In-hospital mortality (`hospdead`)** without post-discharge data leakage.
2. **Hospital length of stay (`slos`)**, comparing raw vs. `log1p`-transformed targets.
3. **Unsupervised patient acuity tiers** via K-Means clustering.

* **Full Report:** [`reports/CS4650_CapstoneProjectReport.pdf`](reports/CS4650_CapstoneProjectReport.pdf)
* **Notebook:** [`notebooks/support2_capstone.ipynb`](notebooks/support2_capstone.ipynb)
* **Dataset:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/880/support2) | [Kaggle](https://www.kaggle.com/datasets/joebeachcapital/support2)

---

## Preventing Data Leakage
Many public notebooks on SUPPORT2 leak post-outcome columns. Before training, we audited correlations and dropped all post-Day-3 and outcome-leaking features:
* **Future/outcome columns dropped:** `death`, `d.time`, `avtisst`, `dnrday`
* **Cost/billing leakage dropped:** `charges`, `totcst`, `totmcst`
* **Prior model scores & redundant surveys dropped:** `surv2m`, `surv6m`, `prg2m`, `prg6m`, `adlp`, `adls` (retained `adlsc`)
* **Missingness flags:** Added binary `_missing` indicators for clinical labs (`urine`, `glucose`, `bun`, `alb`, `bili`, `pafi`) since missing tests carry predictive signal.

---

## Key Results (Test Set, `n = 1,821`)

### RQ1: Cohort Mortality & Missingness
* Overall in-hospital mortality is **25.92%** (`2,360 / 9,105`), ranging from **60.74%** in Coma and **52.67%** in MOSF w/Malignancy down to **5.66%** in Colon Cancer.
* Missing-lab indicators (`urine_missing`, `alb_missing`) ranked inside the **top 15 SHAP features** for mortality risk.

### RQ2: Unsupervised Acuity Clustering (K-Means, `k = 3`)
Clustering solely on 6 Day-3 vitals/severity scores (`aps`, `sps`, `scoma`, `meanbp`, `hrt`, `crea`) separated patients into distinct post-hoc mortality tiers:
| Acuity Tier | Test Patients | In-Hospital Mortality |
| :--- | :---: | :---: |
| **Low** | 1,203 (66.1%) | **11.7%** |
| **Medium** *(high `crea` cluster)* | 129 (7.1%) | **38.8%** |
| **High** | 489 (26.9%) | **57.5%** |

### RQ3: Length-of-Stay Regression (`slos`)
Because `slos` is heavily right-skewed (`skew = 4.62`, max `343` days), applying `log1p(slos)` reduced MAE by 1.3–1.7 days across all models:
| Model | Target | RMSE (days) | MAE (days) | R² | R² (log scale) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mean Baseline | — | 21.61 | 12.60 | 0.00 | n/a |
| Ridge | `log1p` | 21.06 | 10.48 | 0.051 | 0.17 |
| Random Forest | `raw` | **20.27** | 11.32 | **0.121** | 0.09 |
| Random Forest | `log1p` | 20.50 | **9.92** | 0.101 | 0.26 |
| LightGBM | `log1p` | 20.50 | 9.95 | 0.101 | **0.27** |

### RQ4: Leak-Free In-Hospital Mortality (`hospdead`)
Because the target is imbalanced (~25.9% positive), we prioritized **PR-AUC (Average Precision)** alongside ROC-AUC:
| Model | ROC-AUC | PR-AUC (AP) |
| :--- | :---: | :---: |
| **Logistic Regression** | **0.88** | **0.75** |
| Random Forest | 0.88 | 0.72 |
| XGBoost | 0.87 | 0.72 |
| LightGBM | 0.87 | 0.71 |

* On the test set (`1,821` patients), Logistic Regression achieved ~80% accuracy (`1,097` TN, `365` TP, `252` FP, `107` FN).
* Top SHAP drivers: `sps`, `aps`, `scoma`, `age`, `dzgroup_CHF`, `adlsc`, `dzgroup_Coma`, `urine_missing`, and `alb_missing`.

![ROC and PR Curve Comparison](images/roc_pr_curves.png)
![SHAP Beeswarm Plot](images/shap_summary.png)

---

## How to Run Locally
```bash
pip install -r requirements.txt
jupyter notebook notebooks/support2_capstone.ipynb
```
*(The notebook loads the SUPPORT2 dataset automatically via `ucimlrepo`.)*

## Team Contributions
* **Marco Joson:** Data collection, initial EDA, RQ1, preprocessing & train/test splitting, RQ4, report formatting.
* **Garrison Manson:** Column leakage audit and exclusion documentation.
* **Lucia Maturino Iniguez:** Capstone report and formatting.
* **Stephen Patpatyan:** RQ3 (`slos` vs. `log1p(slos)` regression, residual & coefficient plots).
* **Caleb Szeto:** Model evaluation discussion (Sections 6 & 7).
* **Amir Soleymani Kho:** RQ2 (K-Means acuity clustering).