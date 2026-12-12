# ClearScore — Interpretable Borrower Default Risk Modeling

ClearScore uses the Home Credit Default Risk dataset to predict whether a loan applicant will experience payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`). The project covers data cleaning, exploratory analysis, feature engineering, classification, threshold tuning, and model explainability.

## Setup on Windows

Use Python 3.11 and PowerShell. During review, check out `feat/phase-5` to access the Phase 5 notebook, dashboard, and exported results.

```powershell
git clone https://github.com/Syedmashaf-14/ClearScore-Interpretable-Borrower-Default-Risk-Modeling.git ClearScore
cd ClearScore
git switch feat/phase-5
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Dataset

Download the Home Credit Default Risk ZIP from **Google Classroom (GCR)**. Extract the `home-credit-default-risk` folder into `dataset/` so that the notebook can find these files:

| Path | Expected shape | Role |
| --- | --- | --- |
| `dataset/home-credit-default-risk/application_train.csv` | 307,511 rows × 122 columns | Labelled data for training, validation, and held-out evaluation |
| `dataset/home-credit-default-risk/application_test.csv` | 48,744 rows × 121 columns | Unlabelled data for optional inference |
| `dataset/home-credit-default-risk/HomeCredit_columns_description.csv` | — | Data dictionary |

Keep raw CSV and ZIP files local. Git ignores `dataset/`, `data/`, and raw CSV and ZIP files.

## Run the notebook

From the repository root, start Jupyter in `notebooks/` so that the relative dataset and report paths resolve correctly.

```powershell
cd .\notebooks
..\venv\Scripts\python.exe -m notebook
```

Open `main.ipynb` and select **Run All**. The notebook splits the labelled data into stratified 70% training, 15% validation, and 15% held-out test sets. Phase 5 compares five classifiers with five-fold stratified cross-validation, chooses thresholds on the validation set, and reports the final metrics on the held-out test set. The final cells regenerate the dashboard files in `reports/`.

## Run the Streamlit dashboard

From the repository root, run:

```powershell
.\venv\Scripts\python.exe -m streamlit run src/file.py
```

Open `http://localhost:8501`. The branch includes the exported files needed to launch the dashboard directly. To regenerate them, run the notebook as described above.

- **Model comparison** shows CV and test ROC-AUC, probabilistic metrics, and class-1 precision, recall, and F1 at default and tuned thresholds.
- **ROC and PR curves** compares the five classifiers on the held-out test set.
- **Explainability** shows odds ratios and threshold-specific error counts for the selected Logistic Regression model.
- **Loan prediction** accepts six applicant features and returns a simulated decision using the selected model and its tuned threshold. Features outside the form use training-set medians or modes. The form is a classroom demonstration.

## Phase 5 results

Vanilla Logistic Regression ranked first by mean CV ROC-AUC (`0.7500 ± 0.0064`) and scored `0.7526` ROC-AUC on the held-out test set. Its tuned threshold of `0.6833` increased held-out class-1 F1 from `0.2636` to `0.2959`. False positives fell from 13,195 to 4,487, and false negatives rose from 1,156 to 2,298.

| File | Purpose |
| --- | --- |
| [`notebooks/main.ipynb`](notebooks/main.ipynb) | Reproducible data preparation, training, evaluation, and exports |
| [`src/file.py`](src/file.py) | Streamlit dashboard and simulation form |
| [`reports/phase5_results.json`](reports/phase5_results.json) | Metrics, odds ratios, and error counts read by the dashboard |
| [`reports/05_roc_pr_curves.png`](reports/05_roc_pr_curves.png) | Combined ROC and Precision–Recall curves |
| [`reports/loan_predictor.joblib`](reports/loan_predictor.joblib) | Fitted preprocessor and model, form defaults, and tuned threshold |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies |
