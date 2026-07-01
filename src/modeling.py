import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestClassifier


MODEL_FORMULA = (
    "Default ~ loan_amnt + term_months + annual_inc "
    "+ dti + delinq_2yrs + inq_last_6mths + open_acc + pub_rec "
    "+ revol_bal + revol_util + total_acc + emp_length_num "
    "+ C(home_ownership) + C(verification_status) + C(purpose)"
)


RF_FEATURES = [
    "loan_amnt",
    "term_months",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "emp_length_num",
    "home_ownership",
    "verification_status",
    "purpose",
]


def fit_logit_model(data_train, data_test):
    """Fit the main Logit PD model and add predictions to train and test."""
    model = smf.glm(
        formula=MODEL_FORMULA,
        data=data_train,
        family=sm.families.Binomial(),
    )

    result = model.fit()

    data_train = data_train.copy()
    data_test = data_test.copy()

    data_train["PD_logit"] = result.predict(data_train)
    data_test["PD_logit"] = result.predict(data_test)

    return result, data_train, data_test


def logit_odds_ratios(result):
    """Return a small table with coefficients, odds ratios and p-values."""
    odds_ratios = pd.DataFrame({
        "Variable": result.params.index,
        "Coefficient": result.params.values,
        "Odds Ratio": np.exp(result.params.values),
        "p-value": result.pvalues.values,
    }).sort_values("p-value")

    return odds_ratios


def fit_probit_model(data_train, data_test):
    """Fit a Probit model as robustness check."""
    model_probit = smf.glm(
        formula=MODEL_FORMULA,
        data=data_train,
        family=sm.families.Binomial(link=sm.families.links.probit()),
    )

    result_probit = model_probit.fit()

    data_test = data_test.copy()
    data_test["PD_probit"] = result_probit.predict(data_test)

    return result_probit, data_test


def fit_random_forest_model(data_train, data_test):
    """Fit a Random Forest benchmark and add predicted PDs to the test set."""
    x_train = pd.get_dummies(data_train[RF_FEATURES], drop_first=True)
    x_test = pd.get_dummies(data_test[RF_FEATURES], drop_first=True)
    x_train, x_test = x_train.align(x_test, join="left", axis=1, fill_value=0)

    y_train = data_train["Default"]

    model_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        random_state=123,
        class_weight="balanced_subsample",
    )

    model_rf.fit(x_train, y_train)

    data_test = data_test.copy()
    data_test["PD_rf"] = model_rf.predict_proba(x_test)[:, 1]

    importance = pd.DataFrame({
        "Variable": x_train.columns,
        "Importance": model_rf.feature_importances_,
    }).sort_values("Importance", ascending=False)

    return model_rf, data_test, importance

