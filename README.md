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
git switch feat/phase-5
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
