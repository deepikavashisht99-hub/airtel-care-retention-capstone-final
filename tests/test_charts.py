"""
Part C — Assertions on the chart contract.

Each test builds one figure, checks one rule from the brief, and closes the
figure with plt.close so later tests do not inherit open Axes. Run from the
repository root:

    pytest -q tests/test_charts.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def test_city_bar_title_has_a_digit():
    """The metro bar chart title must state a finding that includes a number."""
    fig = chart_city_bar(pd.read_csv("data/clean/tickets.csv"))
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_city_bar_ylim_starts_at_zero():
    """Bar length is read from zero; a raised baseline would distort the means."""
    fig = chart_city_bar(pd.read_csv("data/clean/tickets.csv"))
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    plt.close(fig)


def test_city_bar_has_no_legend():
    """City names sit on the category axis, so a legend is not part of the chart."""
    fig = chart_city_bar(pd.read_csv("data/clean/tickets.csv"))
    ax = fig.axes[0]
    assert ax.get_legend() is None
    plt.close(fig)


def test_resolution_hist_title_has_a_digit():
    """The histogram title must include a numeric summary (count or median)."""
    fig = chart_resolution_hist(pd.read_csv("data/clean/tickets.csv"))
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_resolution_hist_has_more_than_5_bars():
    """More than five bins, otherwise the shape of resolution time is hidden."""
    fig = chart_resolution_hist(pd.read_csv("data/clean/tickets.csv"))
    ax = fig.axes[0]
    assert len(ax.patches) > 5
    plt.close(fig)


def test_corr_heatmap_title_has_a_digit():
    """
    The correlation heatmap title must include a number.

    outputs/subscriber_features.csv is produced by Part B. If that file is
    not in the tree yet, skip rather than fail the import of the chart.
    """
    path = "outputs/subscriber_features.csv"
    if not os.path.exists(path):
        pytest.skip("outputs/subscriber_features.csv is not available yet")
    fig = chart_corr_heatmap(pd.read_csv(path))
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)
