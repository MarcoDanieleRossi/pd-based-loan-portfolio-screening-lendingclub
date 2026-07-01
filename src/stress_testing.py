import numpy as np
import pandas as pd
from scipy.stats import norm


def build_high_volatility_periods(data_train, data_test, split_time):
    """Define high-volatility periods from movements in origination variables."""
    data_for_volatility = pd.concat([data_train, data_test], ignore_index=True)

    time_data = data_for_volatility.groupby("time")[[
        "loan_amnt",
        "dti",
        "revol_util",
        "inq_last_6mths",
        "delinq_2yrs",
        "pub_rec",
    ]].mean().reset_index()

    time_data["loan_amnt_change"] = time_data["loan_amnt"].diff().abs()
    time_data["dti_change"] = time_data["dti"].diff().abs()
    time_data["revol_util_change"] = time_data["revol_util"].diff().abs()
    time_data["inq_change"] = time_data["inq_last_6mths"].diff().abs()
    time_data["delinq_change"] = time_data["delinq_2yrs"].diff().abs()
    time_data["pub_rec_change"] = time_data["pub_rec"].diff().abs()

    change_cols = [
        "loan_amnt_change",
        "dti_change",
        "revol_util_change",
        "inq_change",
        "delinq_change",
        "pub_rec_change",
    ]

    for col in change_cols:
        col_std = time_data[col].std()
        if pd.isna(col_std) or col_std == 0:
            col_std = 1
        time_data[col + "_std"] = time_data[col].fillna(0) / col_std

    time_data["volatility_score"] = time_data[[col + "_std" for col in change_cols]].mean(axis=1)

    volatility_threshold = time_data.loc[time_data["time"] <= split_time, "volatility_score"].quantile(0.75)

    time_data["HighVolatility"] = 0
    time_data.loc[time_data["volatility_score"] >= volatility_threshold, "HighVolatility"] = 1

    return time_data


def compare_policy_by_volatility(data_test, time_data):
    """Compare the balanced policy in normal and high-volatility periods."""
    data_test = data_test.drop(columns=["HighVolatility"], errors="ignore").copy()
    data_test = pd.merge(data_test, time_data[["time", "HighVolatility"]], on="time", how="left")

    balanced_test = data_test[data_test["Accept_balanced"] == True].copy()

    policy_vol_table = balanced_test.groupby("HighVolatility")[[
        "Default",
        "PD_logit",
        "int_rate",
        "loan_amnt",
        "Expected_loss_proxy",
        "Expected_profit_proxy",
    ]].mean().reset_index()

    policy_vol_table["Observations"] = balanced_test.groupby("HighVolatility").size().values

    return data_test, policy_vol_table


def run_stress_scenario(data_train, data_test, time_data, logit_result, balanced_threshold, lgd_assumption=0.60):
    """Apply relative shocks to borrower variables and recompute stressed PDs."""
    data_train = data_train.drop(columns=["HighVolatility"], errors="ignore").copy()
    data_train = pd.merge(data_train, time_data[["time", "HighVolatility"]], on="time", how="left")

    stress_reference = data_train.query("HighVolatility == 1").copy()

    if len(stress_reference) == 0:
        stress_reference = data_train.copy()

    data_stress = data_test.copy()

    data_stress["dti"] = (data_stress["dti"] * 1.25).clip(upper=stress_reference["dti"].quantile(0.95))
    data_stress["revol_util"] = (data_stress["revol_util"] * 1.20).clip(upper=stress_reference["revol_util"].quantile(0.95))
    data_stress["inq_last_6mths"] = (data_stress["inq_last_6mths"] + 1).clip(upper=stress_reference["inq_last_6mths"].quantile(0.95))
    data_stress["delinq_2yrs"] = (data_stress["delinq_2yrs"] + 1).clip(upper=stress_reference["delinq_2yrs"].quantile(0.95))
    data_stress["pub_rec"] = (data_stress["pub_rec"] + 1).clip(upper=stress_reference["pub_rec"].quantile(0.95))
    data_stress["annual_inc"] = (data_stress["annual_inc"] * 0.85).clip(lower=stress_reference["annual_inc"].quantile(0.05))

    data_stress["PD_logit_stress"] = logit_result.predict(data_stress)
    data_stress["Expected_loss_proxy_stress"] = data_stress["PD_logit_stress"] * lgd_assumption * data_stress["loan_amnt"]
    data_stress["Expected_profit_proxy_stress"] = data_stress["Expected_interest_proxy"] - data_stress["Expected_loss_proxy_stress"]

    data_stress["Accept_balanced_stress"] = data_stress["PD_logit_stress"] <= balanced_threshold

    accepted_baseline = data_test[data_test["Accept_balanced"] == True].copy()
    accepted_stress = data_stress[data_stress["Accept_balanced_stress"] == True].copy()

    stress_table = pd.DataFrame({
        "Scenario": ["Baseline balanced policy", "Stressed balanced policy"],
        "Selected loans": [len(accepted_baseline), len(accepted_stress)],
        "Selection rate": [len(accepted_baseline) / len(data_test), len(accepted_stress) / len(data_stress)],
        "Mean PD": [accepted_baseline["PD_logit"].mean(), accepted_stress["PD_logit_stress"].mean()],
        "Historical default rate of selected loans": [accepted_baseline["Default"].mean(), accepted_stress["Default"].mean()],
        "Expected loss proxy": [accepted_baseline["Expected_loss_proxy"].mean(), accepted_stress["Expected_loss_proxy_stress"].mean()],
        "Expected profit proxy": [accepted_baseline["Expected_profit_proxy"].mean(), accepted_stress["Expected_profit_proxy_stress"].mean()],
    })

    return data_stress, accepted_baseline, accepted_stress, stress_table


def make_vasicek_table(accepted_baseline, accepted_stress, rho=0.15):
    """Compute a simple Vasicek-style worst-case PD table."""
    accepted_baseline = accepted_baseline.copy()
    accepted_stress = accepted_stress.copy()

    accepted_baseline["WCPD"] = _vasicek_pd(accepted_baseline["PD_logit"], rho)
    accepted_stress["WCPD"] = _vasicek_pd(accepted_stress["PD_logit_stress"], rho)

    vasicek_policy_table = pd.DataFrame({
        "Scenario": ["Baseline selected portfolio", "Stressed selected portfolio"],
        "Mean PD": [accepted_baseline["PD_logit"].mean(), accepted_stress["PD_logit_stress"].mean()],
        "Mean WCPD": [accepted_baseline["WCPD"].mean(), accepted_stress["WCPD"].mean()],
    })

    return accepted_baseline, accepted_stress, vasicek_policy_table


def make_vasicek_sensitivity_table(accepted_baseline, accepted_stress, rho_values=None):
    """Check how WCPD changes for different asset correlation assumptions."""
    if rho_values is None:
        rho_values = [0.05, 0.15, 0.25]

    rows = []

    for rho in rho_values:
        baseline_wcpd = _vasicek_pd(accepted_baseline["PD_logit"], rho)
        stress_wcpd = _vasicek_pd(accepted_stress["PD_logit_stress"], rho)

        rows.append({
            "rho": rho,
            "Baseline mean WCPD": baseline_wcpd.mean(),
            "Stressed mean WCPD": stress_wcpd.mean(),
        })

    return pd.DataFrame(rows)


def _vasicek_pd(pd_series, rho):
    pd_series = pd_series.clip(0.000001, 0.999999)
    return norm.cdf((norm.ppf(pd_series) + np.sqrt(rho) * norm.ppf(0.999)) / np.sqrt(1 - rho))

