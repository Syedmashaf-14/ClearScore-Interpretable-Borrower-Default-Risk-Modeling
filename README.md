# ClearScore: Interpretable Borrower Default Risk Modeling

An end-to-end credit risk modeling pipeline built on the Home Credit Default Risk dataset.

## Project Structure

- `notebooks/` — Main Jupyter notebook (`main.ipynb`)
- `src/` — Streamlit dashboard (`file.py`)
- `reports/` — Evaluation plots and dashboard files
- `slides/` — Final presentation deck
- `requirements.txt` — Pinned dependencies

## Setup Instructions

Use Python 3.11 and PowerShell.

```powershell
git clone https://github.com/Syedmashaf-14/ClearScore-Interpretable-Borrower-Default-Risk-Modeling.git ClearScore
cd ClearScore
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Dataset Download Steps

1. Download the Home Credit Default Risk ZIP from Google Classroom (GCR).
2. Extract the `home-credit-default-risk` folder into `dataset/`. The expected path is `dataset/home-credit-default-risk/application_train.csv`. Keep `application_test.csv` and `HomeCredit_columns_description.csv` in the same folder.
3. Keep the raw CSV and ZIP files local.

## Run the Notebook

```powershell
cd notebooks
..\venv\Scripts\python.exe -m notebook
```

Open `main.ipynb` and select **Run All** to reproduce the evaluation and regenerate the dashboard files.

## Run the Streamlit Dashboard

From the `ClearScore` folder, run:

```powershell
.\venv\Scripts\python.exe -m streamlit run src/file.py
```

Open `http://localhost:8501` to view the model comparison, ROC and precision–recall curves, odds ratios, and loan prediction demo.

## Final Model Leaderboard

| Model | CV ROC-AUC (mean ± SD) | Test ROC-AUC | Tuned threshold | Tuned test F1 |
| --- | ---: | ---: | ---: | ---: |
| Vanilla Logistic Regression | 0.7500 ± 0.0064 | 0.7526 | 0.6833 | 0.2959 |
| Ridge Logistic Regression | 0.7500 ± 0.0064 | 0.7527 | 0.6853 | 0.2949 |
| Lasso Logistic Regression | 0.7495 ± 0.0064 | 0.7527 | 0.6884 | 0.2944 |
| Random Forest | 0.7444 ± 0.0056 | 0.7492 | 0.5754 | 0.2919 |
| Decision Tree | 0.7234 ± 0.0063 | 0.7287 | 0.6301 | 0.2819 |

See the [full test metrics](reports/phase5_results.json) and [consolidated report](reports/ClearScore-Consolidated-Report.pdf).
