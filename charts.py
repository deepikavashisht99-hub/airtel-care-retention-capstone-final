"""
Part C — Chart functions that return a matplotlib Figure and never save it.

The Agg backend is selected before pyplot is imported so the tests can run
without a display. Each figure's Axes title includes a digit (the finding
and its number). Tests also require the bar chart's y-axis to start at 0
with no legend, and the histogram to have more than five bars.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Same four metros as the ANOVA and the confidence intervals.
METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets: pd.DataFrame) -> pd.DataFrame:
    """
    Keep rows with a numeric resolution_hours.

    Callers pass the raw ticket file, where open tickets have an empty
    resolution cell. Those blanks may already be NaN (default read_csv) or
    still be empty strings (a string-dtype read). Either way they are
    dropped, and the remaining hours are floats, so mean and hist see only
    closed tickets.
    """
    df = tickets.copy()
    if df["resolution_hours"].dtype == object:
        df = df[df["resolution_hours"].astype(str).str.strip() != ""].copy()
    df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    return df.dropna(subset=["resolution_hours"])


def chart_city_bar(tickets: pd.DataFrame):
    """
    Bar chart of mean closed-ticket resolution hours in the four metro cities.

    Bars are drawn in Bengaluru, Delhi, Hyderabad, Mumbai order. The title
    names the slowest city and its mean (so the title contains a digit).
    The y-axis is forced to start at 0 — a bar chart that starts above zero
    exaggerates gaps between cities. No legend is drawn; the category axis
    already names the cities.
    """
    df = _closed(tickets)
    means = (
        df.loc[df["city"].isin(METRO)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO)
    )
    slowest_city = means.idxmax()
    slowest_hours = float(means.max())
    fig, ax = plt.subplots(figsize=(7, 4))
    # No bar labels: a legend would be redundant and the tests require none.
    ax.bar(means.index.astype(str), means.to_numpy(), color="#1f4e79")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    ax.set_xlabel("City")
    ax.set_title(
        f"{slowest_city} averages {slowest_hours:.1f} hours, slowest of 4 metros"
    )
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets: pd.DataFrame):
    """
    Histogram of closed-ticket resolution_hours.

    Twenty bins are used so the axes have more than five bars (each bin is
    one Rectangle in ax.patches). The title quotes the closed-ticket count
    and the median, both digits, which is the point of the chart: the centre
    sits near 22 hours with a long right tail.
    """
    df = _closed(tickets)
    hours = df["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=20, color="#2e7d32", edgecolor="white")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Closed tickets")
    ax.set_title(
        f"{len(df)} closed tickets, median resolution {float(hours.median()):.1f} hours"
    )
    fig.tight_layout()
    return fig


def _strongest_abs_correlation(corr: pd.DataFrame) -> float:
    """
    Largest absolute correlation off the diagonal.

    The diagonal is always 1 and is not a finding. NaNs (a constant or
    all-missing column) are ignored. If nothing finite remains, return 0
    so the chart title still contains a digit.
    """
    if corr.shape[0] < 2:
        return 0.0
    matrix = corr.abs().to_numpy(dtype=float).copy()
    np.fill_diagonal(matrix, np.nan)
    finite = matrix[np.isfinite(matrix)]
    if finite.size == 0:
        return 0.0
    return float(finite.max())


def chart_corr_heatmap(features: pd.DataFrame):
    """
    Heatmap of the Pearson correlation matrix of numeric feature columns.

    Non-numeric columns (ids, line, contract, free text) are left out;
    corr() would drop them anyway. The title states how many numeric
    columns were used and the strongest absolute off-diagonal correlation,
    so the title contains a digit. A colour bar is attached as a second
    axes; the title is set on the heatmap axes, which stays fig.axes[0].
    Nothing is saved.
    """
    numeric = features.select_dtypes(include="number")
    corr = numeric.corr()
    n_cols = int(corr.shape[0])
    strongest = _strongest_abs_correlation(corr)
    fig, ax = plt.subplots(figsize=(8, 6))
    if n_cols == 0:
        ax.set_title("No numeric feature columns (0)")
        fig.tight_layout()
        return fig
    image = ax.imshow(corr.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    positions = list(range(n_cols))
    ax.set_xticks(positions)
    ax.set_yticks(positions)
    ax.set_xticklabels(list(corr.columns), rotation=45, ha="right")
    ax.set_yticklabels(list(corr.columns))
    ax.set_title(
        f"Strongest |correlation| is {strongest:.2f} across {n_cols} numeric columns"
    )
    fig.tight_layout()
    return fig
