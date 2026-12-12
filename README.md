# ClearScore: Interpretable Borrower Default Risk Modeling

An end-to-end credit risk modeling pipeline built on the Home Credit Default Risk dataset.

## Project Structure
- notebooks/ : Main Jupyter notebook (main.ipynb)
- src/ : Modular Python scripts
- reports/ : Evaluation plots and SHAP reports
- slides/ : Final presentation deck
- requirements.txt : Pinned dependencies

## Setup Instructions
1. Clone the repository:
   git clone https://github.com/Syedmashaf-14/ClearScore-Interpretable-Borrower-Default-Risk-Modeling.git
2. Install dependencies:
   pip install -r requirements.txt

## Dataset Download Steps
1. Download Home Credit Default Risk (application_train.csv, application_test.csv) from Kaggle/GCR.
2. Place CSV files inside the dataset/ folder.

## Model Leaderboard
| Model | Validation ROC-AUC | Validation PR-AUC | Brier Score | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Baseline Logistic Regression | - | - | - | Phase 2 Baseline |
| LightGBM | - | - | - | Tuned + Domain Features |
| XGBoost | - | - | - | Tuned + Domain Features |
