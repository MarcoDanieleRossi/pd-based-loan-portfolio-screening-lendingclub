import matplotlib.pyplot as plt
import pandas as pd


def create_policy_table(data_train, data_test, lgd_assumption=0.60):
    """Create simple conservative, balanced and growth portfolio policies."""
    data_test = data_test.copy()

    thresholds = {
        "Conservative": data_train["PD_logit"].quantile(0.40),
        "Balanced": data_train["PD_logit"].quantile(0.60),
        "Growth": data_train["PD_logit"].quantile(0.80),
    }

    data_test["Select_no_screening"] = True
    data_test["Accept_conservative"] = data_test["PD_logit"] <= thresholds["Conservative"]
    data_test["Accept_balanced"] = data_test["PD_logit"] <= thresholds["Balanced"]
    data_test["Accept_growth"] = data_test["PD_logit"] <= thresholds["Growth"]

    data_test["Expected_loss_proxy"] = data_test["PD_logit"] * lgd_assumption * data_test["loan_amnt"]
    data_test["Expected_interest_proxy"] = (data_test["int_rate"] / 100) * data_test["loan_amnt"]
    data_test["Expected_profit_proxy"] = data_test["Expected_interest_proxy"] - data_test["Expected_loss_proxy"]

    policy_table = pd.DataFrame([
        _policy_summary(data_test, "Select_no_screening", "No screening"),
        _policy_summary(data_test, "Accept_conservative", "Conservative"),
        _policy_summary(data_test, "Accept_balanced", "Balanced"),
        _policy_summary(data_test, "Accept_growth", "Growth"),
    ])

    return data_test, policy_table, thresholds


def _policy_summary(data_test, policy_column, policy_name):
    selected = data_test[data_test[policy_column] == True].copy()

    return pd.Series({
        "Policy": policy_name,
        "Selected loans": len(selected),
        "Selection rate": len(selected) / len(data_test),
        "Observed default rate": selected["Default"].mean(),
        "Mean predicted PD": selected["PD_logit"].mean(),
        "Average interest rate": selected["int_rate"].mean(),
        "Average loan amount": selected["loan_amnt"].mean(),
        "Expected loss proxy": selected["Expected_loss_proxy"].mean(),
        "Expected profit proxy": selected["Expected_profit_proxy"].mean(),
    })


def plot_policy_tradeoff(policy_table, save_path=None):
    """Plot selection rate and observed default rate for the policy table."""
    plt.figure(figsize=(7, 5))
    plt.plot(policy_table["Policy"], policy_table["Selection rate"], marker="o", label="Selection rate")
    plt.plot(policy_table["Policy"], policy_table["Observed default rate"], marker="o", label="Observed default rate")
    plt.ylabel("Rate")
    plt.legend(loc="best")
    plt.tight_layout()

    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
