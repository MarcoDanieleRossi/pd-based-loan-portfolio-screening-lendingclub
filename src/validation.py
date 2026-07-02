import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import beta, binomtest
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve


def make_validation_table(data_test):
    """Compare the main PD models using Brier Score and AUC."""
    y_true = data_test["Default"]

    validation_table = pd.DataFrame({
        "Model": ["Logit", "Probit", "Random Forest"],
        "Brier Score": [
            brier_score_loss(y_true, data_test["PD_logit"]),
            brier_score_loss(y_true, data_test["PD_probit"]),
            brier_score_loss(y_true, data_test["PD_rf"]),
        ],
        "AUC": [
            roc_auc_score(y_true, data_test["PD_logit"]),
            roc_auc_score(y_true, data_test["PD_probit"]),
            roc_auc_score(y_true, data_test["PD_rf"]),
        ],
        "Mean PD": [
            data_test["PD_logit"].mean(),
            data_test["PD_probit"].mean(),
            data_test["PD_rf"].mean(),
        ],
        "Observed default rate": [y_true.mean(), y_true.mean(), y_true.mean()],
    })

    return validation_table


def make_confusion_matrix_table(data_train, data_test):
    """Create a simple confusion matrix for the Logit model."""
    y_true = data_test["Default"]
    classification_threshold = data_train["PD_logit"].mean()
    logit_class = (data_test["PD_logit"] >= classification_threshold).astype(int)

    cm = confusion_matrix(y_true, logit_class)
    cm_table = pd.DataFrame(
        cm,
        index=["Observed non-default", "Observed default"],
        columns=["Predicted non-default", "Predicted default"],
    )

    return cm_table, classification_threshold


def make_binomial_backtest(data_test):
    """Backtest the average Logit PD with a simple binomial test."""
    n_test = len(data_test)
    observed_defaults = int(data_test["Default"].sum())
    average_predicted_pd = data_test["PD_logit"].mean()

    binom_result = binomtest(
        k=observed_defaults,
        n=n_test,
        p=average_predicted_pd,
        alternative="two-sided",
    )

    jeffreys_low = beta.ppf(0.025, observed_defaults + 0.5, n_test - observed_defaults + 0.5)
    jeffreys_high = beta.ppf(0.975, observed_defaults + 0.5, n_test - observed_defaults + 0.5)

    backtest_table = pd.DataFrame({
        "Observations": [n_test],
        "Observed defaults": [observed_defaults],
        "Observed default rate": [data_test["Default"].mean()],
        "Average predicted PD": [average_predicted_pd],
        "Binomial p-value": [binom_result.pvalue],
        "Jeffreys lower 95%": [jeffreys_low],
        "Jeffreys upper 95%": [jeffreys_high],
    })

    return backtest_table


def make_calibration_table(data_test):
    """Create a calibration table by Logit PD decile."""
    data_test = data_test.copy()
    data_test["pd_decile"] = pd.qcut(
        data_test["PD_logit"],
        q=10,
        labels=False,
        duplicates="drop",
    )

    calibration_table = data_test.groupby("pd_decile").agg(
        loans=("Default", "size"),
        mean_pd=("PD_logit", "mean"),
        observed_default_rate=("Default", "mean"),
    ).reset_index()

    return calibration_table


def plot_roc_curves(data_test, save_path=None):
    """Plot ROC curves for Logit, Probit and Random Forest."""
    y_true = data_test["Default"]

    plt.figure(figsize=(7, 5))
    fpr_logit, tpr_logit, _ = roc_curve(y_true, data_test["PD_logit"])
    fpr_probit, tpr_probit, _ = roc_curve(y_true, data_test["PD_probit"])
    fpr_rf, tpr_rf, _ = roc_curve(y_true, data_test["PD_rf"])

    plt.plot(fpr_logit, tpr_logit, label="Logit")
    plt.plot(fpr_probit, tpr_probit, label="Probit")
    plt.plot(fpr_rf, tpr_rf, label="Random Forest")
    plt.plot([0, 1], [0, 1], color="black", linestyle="dashed")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend(loc="best")
    plt.tight_layout()
    _save_or_show(save_path)


def plot_calibration_curves(data_test, save_path=None):
    """Plot calibration curves for the three models."""
    y_true = data_test["Default"]

    plt.figure(figsize=(7, 5))
    fop_logit, mpv_logit = calibration_curve(y_true, data_test["PD_logit"], n_bins=10, strategy="quantile")
    fop_probit, mpv_probit = calibration_curve(y_true, data_test["PD_probit"], n_bins=10, strategy="quantile")
    fop_rf, mpv_rf = calibration_curve(y_true, data_test["PD_rf"], n_bins=10, strategy="quantile")

    plt.plot([0, 1], [0, 1], color="black", label="Perfect calibration")
    plt.plot(mpv_logit, fop_logit, marker="o", label="Logit")
    plt.plot(mpv_probit, fop_probit, marker="o", label="Probit")
    plt.plot(mpv_rf, fop_rf, marker="o", label="Random Forest")
    plt.xlabel("Mean predicted PD")
    plt.ylabel("Observed default rate")
    plt.legend(loc="best")
    plt.tight_layout()
    _save_or_show(save_path)


def _save_or_show(save_path):
    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
