"""
Part D — Churn model, leakage check, imbalance handling, and outreach threshold.

Every random choice uses random_state / seed 42. Economics are in INR.

How to run (after Part B wrote outputs/subscriber_features.csv):
    python part_d_model.py
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Fixed set-up constants from the brief
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_FEATURES = ["line", "contract"]
CANDIDATES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CONTACT_COST = 500
RETENTION_RATE = 0.35
RETENTION_VALUE = 4800
THRESHOLDS = [round(x, 2) for x in np.arange(0.10, 0.71, 0.05)]


def load_features(path: str = "outputs/subscriber_features.csv") -> pd.DataFrame:
    """
    Read the feature table in file order (subscriber_id). Do not sort/shuffle.

    Empty tickets_90d / high_priority_tickets become 0 (no ticket ⇒ count 0).
    """
    df = pd.read_csv(path)
    for col in ("tickets_90d", "high_priority_tickets"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    # avg_resolution_hours may be empty for subscribers with no closed ticket
    df["avg_resolution_hours"] = pd.to_numeric(df["avg_resolution_hours"], errors="coerce")
    df["usage_change_pct"] = pd.to_numeric(df["usage_change_pct"], errors="coerce")
    df["usage_3m_avg_gb"] = pd.to_numeric(df["usage_3m_avg_gb"], errors="coerce")
    return df


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Dummy-encode line and contract BEFORE the split (drop_first=True → 12 cols).
    """
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL_FEATURES, drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return X, y


def single_feature_auc(x: np.ndarray, y: np.ndarray) -> float:
    """Direction-free single-feature ROC-AUC: max(auc, 1 - auc)."""
    # Constant feature → undefined; treat as 0.5
    if np.nanstd(x) == 0 or len(np.unique(y)) < 2:
        return 0.5
    # Fill NaNs with median for the scan only
    x2 = x.copy().astype(float)
    med = np.nanmedian(x2)
    x2[np.isnan(x2)] = med
    try:
        a = roc_auc_score(y, x2)
    except ValueError:
        return 0.5
    return float(max(a, 1.0 - a))


def build_models() -> dict[str, Any]:
    """Return the 16 named model instances required by the brief."""
    models: dict[str, Any] = {
        "lr": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=RANDOM_STATE
        ),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        ),
    }
    return models


def net_value(tp: int, fp: int) -> float:
    """Net value in INR: retained churners worth − contact costs."""
    return tp * RETENTION_RATE * RETENTION_VALUE - (tp + fp) * CONTACT_COST


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    df = load_features()
    X, y = encode_features(df)

    # ----- Split -----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    # Preserve index alignment with df for later lookups
    train_idx = X_train.index
    test_idx = X_test.index

    lazy_pred = np.zeros(len(y_test), dtype=int)
    split_baseline = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": float(recall_score(y_test, lazy_pred, zero_division=0)),
    }

    # ----- Leakage scan (11 rows) -----
    # Fill avg_resolution_hours median on ALL rows before single-feature AUC.
    leak_rows = []
    y_all = y.values
    avg_med = float(df["avg_resolution_hours"].median())
    scan_features = list(NUMERIC_FEATURES) + ["retention_offer_declined", "cancellation_reason"]
    for feat in scan_features:
        if feat == "cancellation_reason":
            x = (df["cancellation_reason"].fillna("").astype(str).str.strip() != "").astype(float).values
        elif feat == "avg_resolution_hours":
            x = df[feat].fillna(avg_med).astype(float).values
        else:
            x = pd.to_numeric(df[feat], errors="coerce").astype(float).values
        auc = single_feature_auc(x, y_all)
        leak_rows.append({
            "feature": feat,
            "single_feature_auc": round(auc, 6),
            "flagged": bool(auc >= 0.90),
        })
    pd.DataFrame(leak_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # Leakage model comparison: clean vs clean + two leak columns
    def fit_lr_auc(Xtr, ytr, Xte, yte):
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        )
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        coefs = np.abs(pipe.named_steps["logisticregression"].coef_.ravel())
        return float(roc_auc_score(yte, proba)), coefs, pipe

    clean_auc, clean_coefs, lr_pipe = fit_lr_auc(X_train, y_train, X_test, y_test)

    leak_extra = pd.DataFrame({
        "retention_offer_declined": df.loc[X.index, "retention_offer_declined"].astype(float),
        "cancellation_reason_present": (
            df.loc[X.index, "cancellation_reason"].fillna("").astype(str).str.strip() != ""
        ).astype(float),
    })
    X_leak = pd.concat([X, leak_extra], axis=1)
    Xtr_l, Xte_l = X_leak.loc[train_idx], X_leak.loc[test_idx]
    leak_auc, leak_coefs, _ = fit_lr_auc(Xtr_l, y_train, Xte_l, y_test)
    largest = float(leak_coefs.max())
    # median of the OTHER coefficients (exclude the largest)
    others = np.delete(leak_coefs, leak_coefs.argmax())
    med_other = float(np.median(others)) if len(others) else 0.0

    pd.DataFrame([
        {
            "variant": "clean",
            "test_auc": clean_auc,
            "largest_abs_coefficient": float(np.max(np.abs(clean_coefs))),
            "median_abs_other_coefficients": float(np.median(np.delete(np.abs(clean_coefs), np.abs(clean_coefs).argmax()))),
        },
        {
            "variant": "with_leaks",
            "test_auc": leak_auc,
            "largest_abs_coefficient": largest,
            "median_abs_other_coefficients": med_other,
        },
    ]).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # ----- Model family comparison (16 models, StratifiedKFold 5) -----
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["f1", "roc_auc", "accuracy"]
    comparison_rows = []
    for name, model in build_models().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        t0 = time.perf_counter()
        # Time the whole cross_validate; also per-fit average via fit_time
        cv_out = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True, n_jobs=1
        )
        elapsed = time.perf_counter() - t0
        f1_mean = float(np.mean(cv_out["test_f1"]))
        f1_std = float(np.std(cv_out["test_f1"], ddof=1))
        auc_mean = float(np.mean(cv_out["test_roc_auc"]))
        auc_std = float(np.std(cv_out["test_roc_auc"], ddof=1))
        acc_mean = float(np.mean(cv_out["test_accuracy"]))
        train_acc = float(np.mean(cv_out["train_accuracy"]))
        fit_secs = float(np.mean(cv_out["fit_time"]))
        comparison_rows.append({
            "model": name,
            "cv_f1_mean": f1_mean,
            "cv_f1_std": f1_std,
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": acc_mean,
            "train_accuracy_mean": train_acc,
            "fit_seconds_mean": fit_secs,
        })
        print(f"model {name}: cv_auc={auc_mean:.3f} cv_f1={f1_mean:.3f} ({elapsed:.1f}s)")
    pd.DataFrame(comparison_rows).to_csv("outputs/model_comparison.csv", index=False)

    # ----- Imbalance strategies -----
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xtr_imp = imputer.fit_transform(X_train)
    Xte_imp = imputer.transform(X_test)
    Xtr_sc = scaler.fit_transform(Xtr_imp)
    Xte_sc = scaler.transform(Xte_imp)

    imbalance_rows = []

    # (a) none
    lr_none = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr_none.fit(Xtr_sc, y_train)
    pred = lr_none.predict(Xte_sc)
    proba = lr_none.predict_proba(Xte_sc)[:, 1]
    imbalance_rows.append({
        "strategy": "none",
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    })

    # (b) class_weight balanced
    lr_bal = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")
    lr_bal.fit(Xtr_sc, y_train)
    pred = lr_bal.predict(Xte_sc)
    proba = lr_bal.predict_proba(Xte_sc)[:, 1]
    imbalance_rows.append({
        "strategy": "class_weight_balanced",
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    })

    # (c) SMOTE on scaled training rows only
    smote = SMOTE(random_state=RANDOM_STATE)
    Xtr_sm, ytr_sm = smote.fit_resample(Xtr_sc, y_train)
    split_baseline["smote_train_rows"] = int(len(ytr_sm))
    split_baseline["smote_train_churners"] = int(ytr_sm.sum())
    lr_sm = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr_sm.fit(Xtr_sm, ytr_sm)
    pred = lr_sm.predict(Xte_sc)
    proba = lr_sm.predict_proba(Xte_sc)[:, 1]
    imbalance_rows.append({
        "strategy": "smote",
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    })
    pd.DataFrame(imbalance_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)
        f.write("\n")

    # ----- Threshold by money (plain LR from training split) -----
    # Re-fit the plain pipeline LR used for clean_auc
    lr_pipe.fit(X_train, y_train)
    test_proba = lr_pipe.predict_proba(X_test)[:, 1]
    y_test_arr = y_test.values

    thresh_rows = []
    best_net = -1e18
    best_t = None
    best_f1 = -1.0
    best_f1_t = None
    for t in THRESHOLDS:
        pred_t = (test_proba >= t).astype(int)
        tp = int(((pred_t == 1) & (y_test_arr == 1)).sum())
        fp = int(((pred_t == 1) & (y_test_arr == 0)).sum())
        fn = int(((pred_t == 0) & (y_test_arr == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        nv = net_value(tp, fp)
        thresh_rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "net_value_inr": nv,
        })
        if nv > best_net or (nv == best_net and (best_t is None or t < best_t)):
            best_net = nv
            best_t = t
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-12 and (best_f1_t is None or t < best_f1_t)):
            best_f1 = f1
            best_f1_t = t

    pd.DataFrame(thresh_rows).to_csv("outputs/threshold_table.csv", index=False)

    # net value at F1-optimal threshold
    f1_row = next(r for r in thresh_rows if r["threshold"] == best_f1_t)
    chosen = {
        "threshold": best_t,
        "net_value_inr": best_net,
        "f1_optimal_threshold": best_f1_t,
        "net_value_at_f1_optimal_inr": f1_row["net_value_inr"],
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
        f.write("\n")

    # ----- Coefficients -----
    feature_names = list(X.columns)
    coefs = lr_pipe.named_steps["logisticregression"].coef_.ravel()
    pd.DataFrame({"feature": feature_names, "coefficient": coefs}).to_csv(
        "outputs/lr_coefficients.csv", index=False
    )

    # ----- Out-of-fold scores for everyone -----
    oof_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )
    oof_proba = cross_val_predict(
        oof_pipe, X, y, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    oof_proba = np.round(oof_proba, 4)
    T = float(best_t)
    bands = []
    for p in oof_proba:
        if p >= T:
            bands.append("High")
        elif p >= T / 2:
            bands.append("Medium")
        else:
            bands.append("Low")

    scores = pd.DataFrame({
        "subscriber_id": df["subscriber_id"].values,
        "churn_probability": oof_proba,
        "risk_band": bands,
    })
    scores.to_csv("outputs/churn_scores.csv", index=False)

    oof_auc = float(roc_auc_score(y, oof_proba))
    rows_per_band = {b: int((scores.risk_band == b).sum()) for b in ("High", "Medium", "Low")}
    churn_rate_per_band = {}
    for b in ("High", "Medium", "Low"):
        mask = scores.risk_band == b
        churn_rate_per_band[b] = float(y[mask].mean()) if mask.any() else 0.0

    summary = {
        "oof_roc_auc": oof_auc,
        "threshold": T,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("chosen threshold", chosen)
    print("oof auc", oof_auc)
    print("bands", rows_per_band)


if __name__ == "__main__":
    main()
