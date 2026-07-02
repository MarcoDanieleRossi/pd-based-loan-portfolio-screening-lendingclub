# PD-Based Loan Portfolio Screening Policy on LendingClub Loans

A credit risk project using Logit, Probit and Random Forest models to estimate default probabilities, validate calibration and design threshold-based loan selection policies.

## Business Question

Can estimated probabilities of default be used to design a simple loan portfolio screening policy under different risk appetite levels?

The project is not only a model comparison exercise. The main goal is to translate PD estimates into a practical portfolio selection rule.

## Dataset

The dataset is LendingClub LoanStats3a:

`https://resources.lendingclub.com/LoanStats3a.csv.zip`

The raw dataset is not stored in this repository. The notebook downloads it directly. If the URL is temporarily unavailable, the same file can be downloaded manually and placed in the project folder as `LoanStats3a.csv.zip`.

Because the LendingClub LoanStats data contains accepted loans only, the screening policy is interpreted as a loan portfolio selection rule rather than a full loan origination approval model.

## Project Structure

```text
pd-based-loan-portfolio-screening-lendingclub/
|
|-- README.md
|-- requirements.txt
|-- loan_risk_screening_policy.py
|
|-- notebooks/
|   |-- loan_risk_screening_policy.ipynb
|
|-- reports/
|   |-- figures/
|
|-- src/
    |-- data_preparation.py
    |-- modeling.py
    |-- validation.py
    |-- policy_analysis.py
    |-- stress_testing.py
```

## Methodology

The project includes:

- default definition and data cleaning;
- leakage-aware feature selection;
- time-based train/test split;
- preprocessing rules fitted on the training sample only;
- Logit and Probit PD models;
- Random Forest benchmark;
- Brier Score, ROC/AUC and calibration analysis;
- binomial backtesting and Jeffreys interval;
- threshold-based portfolio policies: No screening, Conservative, Balanced and Growth;
- expected loss and expected profit proxy;
- high-volatility period analysis;
- stress testing with relative borrower-level shocks;
- Vasicek-style worst-case PD and rho sensitivity.

## Leakage-Aware Feature Selection

The main model uses variables available at or near loan origination. Post-performance variables such as `total_pymnt`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d`, `last_pymnt_amnt` and future performance fields are excluded.

`int_rate` is kept only for simple policy economics, because it helps compute an expected interest proxy. It is not used as a predictor in the main PD model.

## How to Run

Install requirements:

```bash
pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter notebook notebooks/loan_risk_screening_policy.ipynb
```

Or run the script:

```bash
python loan_risk_screening_policy.py
```

When the script is executed, it also saves the main figures in:

```text
reports/figures/
```

The saved figures include historical default rate, ROC curve, calibration curve, PD distribution by default status, Random Forest feature importance, policy trade-off, expected loss/profit by policy and stressed PD distribution.

## Limitations

- LendingClub LoanStats contains accepted loans only, so this is portfolio screening rather than full origination underwriting.
- Rejected applications do not have observed repayment performance in this dataset.
- LGD is assumed, so expected loss is only approximate.
- Policy thresholds are illustrative and not fully optimized for profitability.
- The stress scenario is simplified and is not an official regulatory stress test.
- The Random Forest benchmark is less interpretable than the GLM models.

## Possible Extensions

- Add LGD modelling and compute full Expected Loss.
- Add macroeconomic variables from external sources.
- Compare Logit and Random Forest with Gradient Boosting or XGBoost.
- Improve probability calibration with Platt scaling or isotonic regression.
- Perform vintage-based validation.
- Build a Streamlit dashboard for threshold and stress scenario analysis.
