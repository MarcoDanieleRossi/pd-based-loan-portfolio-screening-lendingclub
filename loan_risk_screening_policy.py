from pathlib import Path

import matplotlib.pyplot as plt

from src.data_preparation import load_lendingclub_data, prepare_base_dataset, split_and_preprocess
from src.modeling import fit_logit_model, fit_probit_model, fit_random_forest_model, logit_odds_ratios
from src.validation import (
    make_validation_table,
    make_confusion_matrix_table,
    make_binomial_backtest,
    make_calibration_table,
    plot_roc_curves,
    plot_calibration_curves,
)
from src.policy_analysis import create_policy_table, plot_policy_tradeoff
from src.stress_testing import (
    build_high_volatility_periods,
    compare_policy_by_volatility,
    run_stress_scenario,
    make_vasicek_table,
    make_vasicek_sensitivity_table,
)


def step(message):
    print(f"\n[STEP] {message}", flush=True)


def main():
    lgd_assumption = 0.60
    figures_dir = Path("reports") / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    step("Loading LendingClub dataset")
    loan_data, data_source = load_lendingclub_data()
    print("Dataset source:", data_source)
    print("Raw dataset shape:", loan_data.shape)

    step("Preparing base dataset")
    data, _ = prepare_base_dataset(loan_data)
    print("Dataset shape after cleaning:", data.shape)
    print("Default rate:", round(data["Default"].mean(), 4))

    historical_default_rate = data.groupby("issue_month")["Default"].mean()
    plt.figure(figsize=(8, 5))
    plt.plot(historical_default_rate.index, historical_default_rate.values, marker="o")
    plt.xlabel("Issue month")
    plt.ylabel("Observed default rate")
    plt.title("Historical default rate over time")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(figures_dir / "historical_default_rate.png", dpi=150, bbox_inches="tight")
    plt.close()

    step("Creating time-based train/test split")
    data_train, data_test, preprocessing_info = split_and_preprocess(data)
    split_time = preprocessing_info["split_time"]
    print("Split time:", split_time)
    print("Train observations:", len(data_train))
    print("Test observations:", len(data_test))

    step("Fitting Logit model")
    logit_result, data_train, data_test = fit_logit_model(data_train, data_test)
    print(logit_result.summary())
    print(logit_odds_ratios(logit_result).round(4).head(20))

    step("Fitting Probit model")
    _, data_test = fit_probit_model(data_train, data_test)

    step("Fitting Random Forest benchmark")
    _, data_test, rf_importance = fit_random_forest_model(data_train, data_test)
    print(rf_importance.head(15).round(4))

    rf_top = rf_importance.head(15).sort_values("Importance")
    plt.figure(figsize=(8, 6))
    plt.barh(rf_top["Variable"], rf_top["Importance"])
    plt.xlabel("Importance")
    plt.title("Random Forest feature importance")
    plt.tight_layout()
    plt.savefig(figures_dir / "rf_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    step("Running model validation")
    print(make_validation_table(data_test).round(4))
    cm_table, classification_threshold = make_confusion_matrix_table(data_train, data_test)
    print(cm_table)
    print("Classification threshold:", round(classification_threshold, 4))
    print(make_binomial_backtest(data_test).round(4))
    print(make_calibration_table(data_test).round(4))

    plot_roc_curves(data_test, save_path=figures_dir / "roc_curve.png")
    plot_calibration_curves(data_test, save_path=figures_dir / "calibration_curve.png")

    plt.figure(figsize=(8, 5))
    plt.hist(data_test.loc[data_test["Default"] == 0, "PD_logit"], bins=30, alpha=0.6, label="Non-default")
    plt.hist(data_test.loc[data_test["Default"] == 1, "PD_logit"], bins=30, alpha=0.6, label="Default")
    plt.xlabel("Logit probability of default")
    plt.ylabel("Number of loans")
    plt.title("PD distribution by observed default status")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(figures_dir / "pd_distribution_by_default.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved validation figures in:", figures_dir)

    step("Building loan portfolio policy table")
    data_test, policy_table, thresholds = create_policy_table(
        data_train,
        data_test,
        lgd_assumption=lgd_assumption,
    )
    print(policy_table.round(4))
    plot_policy_tradeoff(policy_table, save_path=figures_dir / "policy_tradeoff.png")

    plt.figure(figsize=(8, 5))
    plt.plot(policy_table["Policy"], policy_table["Expected loss proxy"], marker="o", label="Expected loss proxy")
    plt.plot(policy_table["Policy"], policy_table["Expected profit proxy"], marker="o", label="Expected profit proxy")
    plt.xlabel("Policy")
    plt.ylabel("Amount per selected loan")
    plt.title("Expected loss and expected profit by policy")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(figures_dir / "policy_expected_loss_profit.png", dpi=150, bbox_inches="tight")
    plt.close()

    step("Building high-volatility period analysis")
    time_data = build_high_volatility_periods(data_train, data_test, split_time)
    data_test, policy_vol_table = compare_policy_by_volatility(data_test, time_data)
    print(policy_vol_table.round(4))

    step("Running stress scenario")
    _, accepted_baseline, accepted_stress, stress_table = run_stress_scenario(
        data_train=data_train,
        data_test=data_test,
        time_data=time_data,
        logit_result=logit_result,
        balanced_threshold=thresholds["Balanced"],
        lgd_assumption=lgd_assumption,
    )
    print(stress_table.round(4))

    step("Calculating Vasicek-style worst-case PD")
    accepted_baseline, accepted_stress, vasicek_table = make_vasicek_table(
        accepted_baseline,
        accepted_stress,
        rho=0.15,
    )
    print(vasicek_table.round(4))
    print(make_vasicek_sensitivity_table(accepted_baseline, accepted_stress).round(4))

    plt.figure(figsize=(7, 5))
    plt.hist(accepted_baseline["PD_logit"], bins=30, alpha=0.6, label="Baseline selected PD")
    plt.hist(accepted_stress["PD_logit_stress"], bins=30, alpha=0.6, label="Stressed selected PD")
    plt.xlabel("Probability of default")
    plt.ylabel("Number of loans")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(figures_dir / "stress_pd_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved policy and stress figures in:", figures_dir)

    step("Completed successfully")


if __name__ == "__main__":
    main()
