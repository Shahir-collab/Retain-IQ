"""Reproducible training, calibration, segmentation, and chart generation for Retain-IQ."""

import argparse
import json
import os
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone as sk_clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.economics import default_pilot_power_table, pilot_recruitment_targets, scenario_econ

RANDOM_STATE = 42

SENSITIVE_FIELDS = [
    "ethnic", "marital", "income", "numbcars", "adults", "ownrent",
    "HHstatin", "dwllsize", "dwlltype", "prizm_social_one", "area",
    "truck", "rv", "infobase", "kid0_2", "kid3_5", "kid6_10",
    "kid11_15", "kid16_17", "creditcd", "crclscod",
]

STRUCTURAL_EXCLUDE = ["Customer_ID", "churn", "eqp_band", "eqpdays_clean", "eqp_invalid_flag"]

RATIO_COLS = [
    "usage_decay_ratio", "rev_decay_ratio", "overage_fraction",
    "call_failure_rate", "support_burden_ratio", "peak_opk_ratio",
]


class QuantileWinsoriser(BaseEstimator, TransformerMixin):
    """Fold-safe quantile clipper preserving NaN values."""

    def __init__(self, lower_q=None, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = (
            np.nanquantile(arr, self.lower_q, axis=0) if self.lower_q is not None else None
        )
        self.upper_bounds_ = (
            np.nanquantile(arr, self.upper_q, axis=0) if self.upper_q is not None else None
        )
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        if self.lower_bounds_ is not None:
            mask = ~np.isnan(arr)
            arr = np.where(mask & (arr < self.lower_bounds_), self.lower_bounds_, arr)
        if self.upper_bounds_ is not None:
            mask = ~np.isnan(arr)
            arr = np.where(mask & (arr > self.upper_bounds_), self.upper_bounds_, arr)
        return arr


def safe_divide(num: pd.Series, denom: pd.Series, suffix: str = "") -> pd.DataFrame:
    """Divide series safely, flagging invalid/zero denominators."""
    valid = denom.notna() & (denom > 0)
    ratio = pd.Series(np.nan, index=num.index, name="ratio" + suffix)
    ratio[valid] = num[valid] / denom[valid]
    flag = (~valid).astype(int).rename("denom_invalid" + suffix)
    return pd.concat([ratio, flag], axis=1)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply domain feature engineering strictly on non-sensitive operational fields."""
    out = df.copy()

    for num_c, den_c, col_name, flag_name, suf in [
        ("mou_Mean", "avg3mou", "usage_decay_ratio", "usage_decay_denom_invalid", "_usage_decay"),
        ("rev_Mean", "avg3rev", "rev_decay_ratio", "rev_decay_denom_invalid", "_rev_decay"),
        ("ovrrev_Mean", "rev_Mean", "overage_fraction", "overage_frac_denom_invalid", "_ovr_frac"),
        ("drop_blk_Mean", "attempt_Mean", "call_failure_rate", "call_fail_denom_invalid", "_fail_rate"),
        ("custcare_Mean", "complete_Mean", "support_burden_ratio", "support_burden_denom_invalid", "_support_burden"),
        ("mou_peav_Mean", "mou_opkv_Mean", "peak_opk_ratio", "peak_opk_denom_invalid", "_peak_ratio"),
    ]:
        r = safe_divide(out[num_c], out[den_c], suf)
        out[col_name] = r.iloc[:, 0]
        out[flag_name] = r.iloc[:, 1]

    out["overage_fraction_gt1"] = np.where(
        out["overage_fraction"].isna(), np.nan, (out["overage_fraction"] > 1).astype(float)
    )

    eqp_valid = out["eqpdays"].where(out["eqpdays"] >= 0)
    out["eqpdays_clean"] = eqp_valid
    out["eqp_invalid_flag"] = (out["eqpdays"].isnull() | (out["eqpdays"] < 0)).astype(float)
    out["equip_over_1yr"] = np.where(eqp_valid.isna(), np.nan, (eqp_valid > 365).astype(float))
    out["equip_over_2yr"] = np.where(eqp_valid.isna(), np.nan, (eqp_valid > 730).astype(float))

    out["eqp_x_usage_decay"] = out["eqpdays_clean"] * out["usage_decay_ratio"]
    out["ovr_x_change_mou"] = out["ovrrev_Mean"] * out["change_mou"]
    out["rev_decay_x_months"] = out["rev_decay_ratio"] * out["months"]
    out["eqp_x_totmrc"] = out["eqpdays_clean"] * out["totmrc_Mean"]

    return out


def build_preprocessor(ratio_cols: List[str], other_num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """Create winsorised preprocessing ColumnTransformer."""
    r_pipe = Pipeline([
        ("win", QuantileWinsoriser(lower_q=None, upper_q=0.99)),
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    o_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    c_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer([
        ("ratio", r_pipe, ratio_cols),
        ("other", o_pipe, other_num_cols),
        ("cat", c_pipe, cat_cols),
    ], remainder="drop")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict]]:
    """Compute 10-bin uniform Expected Calibration Error and bin summary."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mp = float(y_prob[mask].mean())
            obs = float(y_true[mask].mean())
            ece += (cnt / n) * abs(obs - mp)
            bins_out.append({
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "n": cnt,
                "mean_pred": round(mp, 4),
                "obs_rate": round(obs, 4),
            })
    return float(ece), bins_out


def oof_auc(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, skf: StratifiedKFold) -> float:
    """Compute 5-fold out-of-fold ROC-AUC."""
    oof = np.zeros(len(X))
    for tr_idx, va_idx in skf.split(X, y):
        p = sk_clone(pipe)
        p.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = p.predict_proba(X.iloc[va_idx])[:, 1]
    return float(roc_auc_score(y, oof))


def save_charts(
    output_dir: str,
    model_rows: List[Dict],
    decile_df: pd.DataFrame,
    calib_bins: List[Dict],
    econ_rows: List[Dict],
) -> None:
    """Generate clean portfolio-ready charts in output_dir."""
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Model Comparison
    mdf = pd.DataFrame(model_rows).sort_values("Test_AUC", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    colors = ["#95a5a6", "#7f8c8d", "#3498db", "#1b4f72"]
    bars = ax.barh(mdf["Model"], mdf["Test_AUC"], color=colors[: len(mdf)])
    ax.set_xlim(0.45, 0.75)
    ax.axvline(0.50, color="#c0392b", linestyle="--", linewidth=1, label="Random (0.50)")
    ax.set_xlabel("Locked Holdout ROC-AUC (n=15,000)")
    ax.set_title("Model Comparison on Locked Holdout Set")
    for bar, val in zip(bars, mdf["Test_AUC"]):
        ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=10)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=160)
    plt.close(fig)

    # 2. Risk Deciles & Calibration
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    sns.barplot(data=decile_df, x="risk_decile", y="churn_rate", color="#2980b9", ax=axes[0])
    axes[0].axhline(0.4956, color="#c0392b", linestyle="--", linewidth=1.2, label="Holdout Avg (49.6%)")
    axes[0].set_title("Observed Churn Rate by Risk Decile (Holdout)")
    axes[0].set_xlabel("Predicted Risk Decile (D10 = Highest)")
    axes[0].set_ylabel("Observed Churn Rate")
    axes[0].legend()

    cdf = pd.DataFrame(calib_bins)
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect Calibration")
    axes[1].plot(cdf["mean_pred"], cdf["obs_rate"], "o-", color="#1b4f72", linewidth=2, label="LightGBM (Holdout)")
    axes[1].set_title("Probability Calibration Curve (10 Uniform Bins)")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Churn Rate")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "risk_deciles_calibration.png"), dpi=160)
    plt.close(fig)

    # 3. Scenario Economics & Break-even
    edf = pd.DataFrame(econ_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    bar_colors = ["#7f8c8d", "#c0392b", "#2980b9", "#27ae60"]
    axes[0].bar(edf["Scenario"], edf["NetContrib($)"] / 1000.0, color=bar_colors)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_title("Single-Arm Net Contribution ($K)\n(Assumption-Based; N=5,173 Treated)")
    axes[0].set_ylabel("Net Contribution ($K)")
    axes[0].tick_params(axis="x", rotation=15)

    x = np.arange(len(edf))
    w = 0.35
    axes[1].bar(x - w / 2, edf["DeltaP_pp"], w, label="Assumed Uplift (pp)", color="#2980b9")
    axes[1].bar(x + w / 2, edf["BE_Uplift(pp)"], w, label="Break-Even Uplift (pp)", color="#e67e22")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(edf["Scenario"], rotation=15)
    axes[1].set_ylabel("Retention Uplift (pp)")
    axes[1].set_title("Assumed vs. Break-Even Uplift")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "economics_breakeven.png"), dpi=160)
    plt.close(fig)


def main(data_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    client_path = os.path.join(data_dir, "Client.csv")
    record_path = os.path.join(data_dir, "Record.csv")
    print(f"Loading data from {data_dir}...")
    client = pd.read_csv(client_path)
    record = pd.read_csv(record_path)
    merged = client.merge(record, on="Customer_ID", how="inner")
    assert merged.shape == (100000, 100), f"Unexpected merged shape: {merged.shape}"

    merged_eng = engineer_features(merged)
    exclude = set(STRUCTURAL_EXCLUDE) | set(SENSITIVE_FIELDS)
    campaign_cols = [c for c in merged_eng.columns if c not in exclude]

    X = merged_eng[campaign_cols].copy()
    y = merged_eng["churn"].copy()

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15 / 0.85, stratify=y_trainval, random_state=RANDOM_STATE
    )

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(include="object").columns.tolist()
    other_num_cols = [c for c in num_cols if c not in RATIO_COLS]

    preprocessor = build_preprocessor(RATIO_COLS, other_num_cols, cat_cols)

    lgb_params = dict(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )

    models = {
        "DummyClassifier (stratified)": Pipeline([
            ("pre", sk_clone(preprocessor)),
            ("model", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
        ]),
        "Logistic Reg. (L2 C=0.1)": Pipeline([
            ("pre", sk_clone(preprocessor)),
            ("model", LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Random Forest (200 trees)": Pipeline([
            ("pre", sk_clone(preprocessor)),
            ("model", RandomForestClassifier(
                n_estimators=200, max_depth=15, min_samples_leaf=30, n_jobs=-1, random_state=RANDOM_STATE
            )),
        ]),
        "LightGBM (400 trees, winsorised)": Pipeline([
            ("pre", sk_clone(preprocessor)),
            ("model", lgb.LGBMClassifier(**lgb_params)),
        ]),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_rows = []
    fitted_lgb = None

    print("Training & evaluating models (5-fold OOF + locked holdout)...")
    for name, pipe in models.items():
        tr_oof_auc = oof_auc(pipe, X_train, y_train, skf)
        fitted = sk_clone(pipe).fit(X_train, y_train)
        test_prob = fitted.predict_proba(X_test)[:, 1]
        row = {
            "Model": name,
            "Train_OOF_AUC": round(tr_oof_auc, 6),
            "Test_AUC": round(float(roc_auc_score(y_test, test_prob)), 6),
            "Test_AP": round(float(average_precision_score(y_test, test_prob)), 6),
            "Test_Brier": round(float(brier_score_loss(y_test, test_prob)), 6),
        }
        model_rows.append(row)
        print(f"  {name:34s} | OOF AUC={row['Train_OOF_AUC']:.4f} | Test AUC={row['Test_AUC']:.4f}")
        if "LightGBM" in name:
            fitted_lgb = fitted

    # Validation threshold selection (strictly before holdout threshold metrics)
    val_prob = fitted_lgb.predict_proba(X_val)[:, 1]
    best_thresh, best_f1 = 0.5, -1.0
    for th in np.linspace(0.20, 0.70, 201):
        score = f1_score(y_val, (val_prob >= th).astype(int))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(th)

    test_prob = fitted_lgb.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_thresh).astype(int)
    ece, calib_bins = compute_ece(y_test.values, test_prob, n_bins=10)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()

    holdout_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, test_prob)), 6),
        "avg_precision": round(float(average_precision_score(y_test, test_prob)), 6),
        "brier": round(float(brier_score_loss(y_test, test_prob)), 6),
        "ece": round(ece, 6),
        "val_f1_threshold": round(best_thresh, 4),
        "precision": round(float(precision_score(y_test, test_pred)), 4),
        "recall": round(float(recall_score(y_test, test_pred)), 4),
        "f1": round(float(f1_score(y_test, test_pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    # Validation-derived decile edges & ABC revenue cutoffs
    decile_edges = np.quantile(val_prob, np.linspace(0.0, 1.0, 11))
    decile_edges[0], decile_edges[-1] = -0.01, 1.01
    test_deciles = pd.cut(
        test_prob, bins=decile_edges, labels=[f"D{i:02d}" for i in range(1, 11)], include_lowest=True
    )

    trainval_rev = merged_eng.loc[X_trainval.index, "rev_Mean"]
    cut_b = float(np.nanquantile(trainval_rev, 0.50))
    cut_a = float(np.nanquantile(trainval_rev, 0.80))

    test_df = merged_eng.loc[X_test.index, [
        "Customer_ID", "churn", "rev_Mean", "eqpdays_clean", "mou_Mean", "custcare_Mean", "overage_fraction"
    ]].copy()
    test_df["pred_prob"] = np.round(test_prob, 6)
    test_df["risk_decile"] = test_deciles.astype(str)
    test_df["abc_segment"] = np.where(
        test_df["rev_Mean"] >= cut_a, "A", np.where(test_df["rev_Mean"] >= cut_b, "B", "C")
    )

    decile_df = (
        test_df.groupby("risk_decile", observed=False)
        .agg(n=("churn", "count"), churn_rate=("churn", "mean"), mean_pred_prob=("pred_prob", "mean"), churners=("churn", "sum"))
        .reset_index()
        .sort_values("risk_decile", ascending=False)
    )
    decile_df["lift"] = decile_df["churn_rate"] / float(y_test.mean())
    decile_df["cum_capture_pct"] = decile_df["churners"].cumsum() / float(y_test.sum()) * 100.0

    # Top-k summary
    sorted_test = test_df.sort_values("pred_prob", ascending=False).reset_index(drop=True)
    topk_rows = []
    for pct in (5, 10, 15, 20):
        k = int(len(sorted_test) * pct / 100)
        sub = sorted_test.iloc[:k]
        topk_rows.append({
            "cutoff": f"Top {pct}%",
            "n": k,
            "obs_churn": round(float(sub["churn"].mean()), 4),
            "lift": round(float(sub["churn"].mean() / y_test.mean()), 3),
            "captured": int(sub["churn"].sum()),
            "pct_captured": round(float(sub["churn"].sum() / y_test.sum() * 100.0), 1),
            "sum_rev_proxy": round(float(sub["rev_Mean"].sum()), 1),
        })

    # Pilot & Economics
    pilot_base = pilot_recruitment_targets(p_control=0.50, delta_p=0.03)
    n_treat_base = pilot_base["n_treat_recruit"]
    econ_rows = [
        scenario_econ("Zero-effect (null)", n_treat_base, 0.50, 0.0, 25, 9, 20, 2, 10000),
        scenario_econ("Low (conservative)", n_treat_base, 0.50, 2.0, 20, 6, 15, 2, 10000),
        scenario_econ("Base", n_treat_base, 0.50, 3.0, 25, 9, 20, 2, 10000),
        scenario_econ("High (optimistic)", n_treat_base, 0.50, 5.0, 30, 12, 25, 2, 10000),
    ]

    # Save artifacts
    joblib.dump(fitted_lgb, os.path.join(output_dir, "churn_model.joblib"))
    test_df.to_csv(os.path.join(output_dir, "holdout_scored.csv"), index=False)

    summary_payload = {
        "dataset": {
            "total_customers": int(len(merged_eng)),
            "churn_rate": round(float(y.mean()), 5),
            "campaign_predictors": len(campaign_cols),
            "sensitive_excluded": len(SENSITIVE_FIELDS),
            "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
            "abc_cutoffs_monthly_rev": {"A_min": round(cut_a, 2), "B_min": round(cut_b, 2)},
        },
        "model_comparison": model_rows,
        "holdout_metrics": holdout_metrics,
        "calibration_bins": calib_bins,
        "risk_deciles": decile_df.round(4).to_dict(orient="records"),
        "topk_capture": topk_rows,
        "pilot_power_table": default_pilot_power_table(),
        "pilot_base": pilot_base,
        "scenario_economics": econ_rows,
    }
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    save_charts(output_dir, model_rows, decile_df.sort_values("risk_decile"), calib_bins, econ_rows)
    print(f"Saved metrics, holdout_scored.csv, model, and charts to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate Retain-IQ churn model.")
    parser.add_argument("--data-dir", default="telecom", help="Directory containing Client.csv and Record.csv")
    parser.add_argument("--output-dir", default="outputs", help="Directory to write metrics, plots, and model")
    args = parser.parse_args()
    main(args.data_dir, args.output_dir)
