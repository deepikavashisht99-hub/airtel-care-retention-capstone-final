"""
Part E5 — Priority queues that blend extraction urgency with churn risk bands.

Builds two queues of 25 tickets from the 293 accepted extractions and writes
outputs/priority_queue.csv (risk-aware) plus outputs/queue_evaluation.json.

How to run (after Parts D and E1):
    python part_e_queue.py
"""

from __future__ import annotations

import json
import os

import pandas as pd

# Sort keys for urgency and risk band.
URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}


def build_joined() -> pd.DataFrame:
    """
    Join accepted extractions with created_at, risk_band, churn_probability, churned.
    """
    extr = pd.read_csv("outputs/extraction_results.csv", dtype=str, keep_default_na=False)
    extr = extr[extr["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    tickets = tickets[["ticket_id", "subscriber_id", "created_at"]]

    scores = pd.read_csv("outputs/churn_scores.csv", dtype=str, keep_default_na=False)
    features = pd.read_csv("outputs/subscriber_features.csv", dtype=str, keep_default_na=False)
    features = features[["subscriber_id", "churned"]]

    df = extr.merge(tickets, on="ticket_id", how="left")
    df = df.merge(scores, on="subscriber_id", how="left")
    df = df.merge(features, on="subscriber_id", how="left")
    df["churn_probability"] = pd.to_numeric(df["churn_probability"], errors="coerce")
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").fillna(0).astype(int)
    return df


def urgency_only_queue(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """Order by urgency → created_at → ticket_id."""
    out = df.copy()
    out["_u"] = out["urgency"].map(URGENCY_RANK)
    out = out.sort_values(["_u", "created_at", "ticket_id"], kind="mergesort")
    return out.head(n).drop(columns=["_u"])


def risk_aware_queue(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """Order by urgency → risk_band → created_at → ticket_id."""
    out = df.copy()
    out["_u"] = out["urgency"].map(URGENCY_RANK)
    out["_b"] = out["risk_band"].map(BAND_RANK)
    out = out.sort_values(["_u", "_b", "created_at", "ticket_id"], kind="mergesort")
    return out.head(n).drop(columns=["_u", "_b"])


def queue_churn_rate(queue: pd.DataFrame, features: pd.DataFrame) -> tuple[int, float]:
    """Distinct subscribers in the queue and their actual churn rate."""
    subs = queue["subscriber_id"].unique()
    sub_df = features[features["subscriber_id"].isin(subs)]
    # features may already be joined; use queue's churned per distinct subscriber
    # Prefer the feature table churned flag.
    feat = pd.read_csv("outputs/subscriber_features.csv", dtype=str, keep_default_na=False)
    feat["churned"] = pd.to_numeric(feat["churned"], errors="coerce").fillna(0).astype(int)
    m = feat[feat["subscriber_id"].isin(subs)]
    n_dist = int(m["subscriber_id"].nunique())
    rate = float(m.drop_duplicates("subscriber_id")["churned"].mean()) if n_dist else 0.0
    return n_dist, rate


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    df = build_joined()
    features = pd.read_csv("outputs/subscriber_features.csv", dtype=str, keep_default_na=False)
    features["churned"] = pd.to_numeric(features["churned"], errors="coerce").fillna(0).astype(int)

    base_rate = float(features["churned"].mean())

    uq = urgency_only_queue(df, 25)
    rq = risk_aware_queue(df, 25)

    # Write risk-aware queue
    out_cols = [
        "ticket_id", "subscriber_id", "urgency", "issue_type",
        "risk_band", "churn_probability",
    ]
    rq[out_cols].to_csv("outputs/priority_queue.csv", index=False)

    u_dist, u_rate = queue_churn_rate(uq, features)
    r_dist, r_rate = queue_churn_rate(rq, features)
    lift = r_rate / base_rate if base_rate else 0.0
    low_band_in_urgency = int((uq["risk_band"] == "Low").sum())

    evaluation = {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": u_dist,
        "urgency_only_churn_rate": round(u_rate, 4),
        "risk_aware_distinct_subscribers": r_dist,
        "risk_aware_churn_rate": round(r_rate, 4),
        "risk_aware_lift": round(lift, 2),
        "urgency_only_low_band_tickets": low_band_in_urgency,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
        f.write("\n")

    print("first risk-aware row:")
    print(rq[out_cols].head(1).to_string(index=False))
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
