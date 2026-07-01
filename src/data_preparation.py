from pathlib import Path

import pandas as pd


DATA_URL = "https://resources.lendingclub.com/LoanStats3a.csv.zip"


def load_lendingclub_data(data_url=DATA_URL, local_path="LoanStats3a.csv.zip"):
    """Load the LendingClub LoanStats3a dataset from URL or local copy."""
    local_data_path = Path(local_path)

    if local_data_path.exists():
        data_source = local_data_path
    else:
        data_source = data_url

    loan_data = pd.read_csv(data_source, skiprows=1, low_memory=False)
    return loan_data, data_source


def prepare_base_dataset(loan_data):
    """Create the default target and keep the variables used in the project."""
    non_default_status = [
        "Fully Paid",
        "Does not meet the credit policy. Status:Fully Paid",
    ]

    default_status = [
        "Charged Off",
        "Default",
        "Does not meet the credit policy. Status:Charged Off",
    ]

    loan_data = loan_data[loan_data["loan_status"].isin(non_default_status + default_status)].copy()

    loan_data["Default"] = 0
    loan_data.loc[loan_data["loan_status"].isin(default_status), "Default"] = 1

    loan_data["issue_d"] = pd.to_datetime(loan_data["issue_d"], format="%b-%Y", errors="coerce")
    loan_data["issue_month"] = loan_data["issue_d"].dt.to_period("M").dt.to_timestamp()

    loan_data["int_rate"] = pd.to_numeric(
        loan_data["int_rate"].astype(str).str.replace("%", "", regex=False),
        errors="coerce",
    )

    loan_data["revol_util"] = pd.to_numeric(
        loan_data["revol_util"].astype(str).str.replace("%", "", regex=False),
        errors="coerce",
    )

    loan_data["term_months"] = pd.to_numeric(
        loan_data["term"].astype(str).str.extract(r"(\d+)")[0],
        errors="coerce",
    )

    loan_data["emp_length_num"] = (
        loan_data["emp_length"]
        .astype(str)
        .str.replace("10+ years", "10", regex=False)
        .str.replace("< 1 year", "0", regex=False)
        .str.extract(r"(\d+)")[0]
    )
    loan_data["emp_length_num"] = pd.to_numeric(loan_data["emp_length_num"], errors="coerce")

    model_variables = [
        "Default",
        "issue_month",
        "loan_amnt",
        "term_months",
        "int_rate",
        "emp_length_num",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "purpose",
        "dti",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
    ]

    data = loan_data[model_variables].copy()

    num_cols = [
        "Default",
        "loan_amnt",
        "term_months",
        "int_rate",
        "emp_length_num",
        "annual_inc",
        "dti",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
    ]

    for col in num_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna().copy()

    time_values = sorted(data["issue_month"].unique())
    time_map = {month: i + 1 for i, month in enumerate(time_values)}
    data["time"] = data["issue_month"].map(time_map)

    data = data.sort_values(by="time").reset_index(drop=True)
    return data, num_cols


def split_and_preprocess(data, train_fraction=0.70):
    """Split by time and fit simple preprocessing rules on the training sample."""
    time_values = sorted(data["time"].unique())
    split_position = int(len(time_values) * train_fraction)
    split_time = time_values[split_position - 1]

    data_train = data.query("time <= @split_time").copy()
    data_test = data.query("time > @split_time").copy()

    data_train, data_test, main_purposes = _group_categories(data_train, data_test)
    data_train, data_test, winsor_limits = _winsorize_from_train(data_train, data_test)

    preprocessing_info = {
        "split_time": split_time,
        "main_purposes": list(main_purposes),
        "winsor_limits": winsor_limits,
    }

    return data_train, data_test, preprocessing_info


def _group_categories(data_train, data_test):
    home_values = ["RENT", "OWN", "MORTGAGE"]
    verification_values = ["Verified", "Source Verified", "Not Verified"]

    data_train.loc[~data_train["home_ownership"].isin(home_values), "home_ownership"] = "OTHER"
    data_test.loc[~data_test["home_ownership"].isin(home_values), "home_ownership"] = "OTHER"

    data_train.loc[~data_train["verification_status"].isin(verification_values), "verification_status"] = "Other"
    data_test.loc[~data_test["verification_status"].isin(verification_values), "verification_status"] = "Other"

    purpose_counts_train = data_train["purpose"].value_counts()
    main_purposes = purpose_counts_train[purpose_counts_train >= 100].index

    data_train.loc[~data_train["purpose"].isin(main_purposes), "purpose"] = "other"
    data_test.loc[~data_test["purpose"].isin(main_purposes), "purpose"] = "other"

    cat_cols = ["home_ownership", "verification_status", "purpose"]

    for col in cat_cols:
        train_levels = set(data_train[col].unique())
        train_mode = data_train[col].mode()[0]
        data_test.loc[~data_test[col].isin(train_levels), col] = train_mode

    return data_train, data_test, main_purposes


def _winsorize_from_train(data_train, data_test):
    winsor_cols = ["annual_inc", "dti", "revol_util", "revol_bal"]
    winsor_limits = {}

    for col in winsor_cols:
        q_low = data_train[col].quantile(0.01)
        q_high = data_train[col].quantile(0.99)
        data_train[col] = data_train[col].clip(q_low, q_high)
        data_test[col] = data_test[col].clip(q_low, q_high)
        winsor_limits[col] = {"low": q_low, "high": q_high}

    return data_train, data_test, winsor_limits

