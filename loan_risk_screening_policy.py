from src.data_preparation import load_lendingclub_data, prepare_base_dataset, split_and_preprocess
from src.modeling import fit_logit_model, fit_probit_model, fit_random_forest_model, logit_odds_ratios
from src.validation import (
    make_validation_table,
    make_confusion_matrix_table,
    make_binomial_backtest,
    make_calibration_table,
)
from src.policy_analysis import create_policy_table
from src.stress_testing import (
    build_high_volatility_periods,
    compare_policy_by_volatility,
    run_stress_scenario,
    make_vasicek_table,
    make_vasicek_sensitivity_table,
)


def main():
    lgd_assumption = 0.60

    loan_data, data_source = load_lendingclub_data()
    print("Dataset source:", data_source)
    print("Raw dataset shape:", loan_data.shape)

    data, _ = prepare_base_dataset(loan_data)
    print("Dataset shape after cleaning:", data.shape)
    print("Default rate:", round(data["Default"].mean(), 4))

    data_train, data_test, preprocessing_info = split_and_preprocess(data)
    split_time = preprocessing_info["split_time"]
    print("Split time:", split_time)
    print("Train observations:", len(data_train))
    print("Test observations:", len(data_test))

    logit_result, data_train, data_test = fit_logit_model(data_train, data_test)
    print(logit_result.summary())
    print(logit_odds_ratios(logit_result).round(4).head(20))

    _, data_test = fit_probit_model(data_train, data_test)
    _, data_test, rf_importance = fit_random_forest_model(data_train, data_test)
    print(rf_importance.head(15).round(4))

    print(make_validation_table(data_test).round(4))
    cm_table, classification_threshold = make_confusion_matrix_table(data_train, data_test)
    print(cm_table)
    print("Classification threshold:", round(classification_threshold, 4))
    print(make_binomial_backtest(data_test).round(4))
    print(make_calibration_table(data_test).round(4))

    data_test, policy_table, thresholds = create_policy_table(
        data_train,
        data_test,
        lgd_assumption=lgd_assumption,
    )
    print(policy_table.round(4))

    time_data = build_high_volatility_periods(data_train, data_test, split_time)
    data_test, policy_vol_table = compare_policy_by_volatility(data_test, time_data)
    print(policy_vol_table.round(4))

    _, accepted_baseline, accepted_stress, stress_table = run_stress_scenario(
        data_train=data_train,
        data_test=data_test,
        time_data=time_data,
        logit_result=logit_result,
        balanced_threshold=thresholds["Balanced"],
        lgd_assumption=lgd_assumption,
    )
    print(stress_table.round(4))

    accepted_baseline, accepted_stress, vasicek_table = make_vasicek_table(
        accepted_baseline,
        accepted_stress,
        rho=0.15,
    )
    print(vasicek_table.round(4))
    print(make_vasicek_sensitivity_table(accepted_baseline, accepted_stress).round(4))


if __name__ == "__main__":
    main()
