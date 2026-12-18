"""
Part C — Statistical evidence on closed tickets and agent training hours.

Closed tickets are the rows of data/clean/tickets.csv whose resolution_hours
cell is non-empty (3,492 rows). Every statistic below uses that population
unless the task says otherwise (the paired test uses data/agents.csv).

Writes:
  outputs/descriptives.csv
  outputs/outliers.csv
  outputs/sampling.csv
  outputs/clt.json
  outputs/hypothesis_tests.csv
  outputs/confidence_intervals.csv
  outputs/error_rates.csv

How to run (from the repository root):
    python part_c_stats.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import stats


# The four cities named in the ANOVA, chi-square and confidence-interval tasks.
METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

# Two-sided 5% tests. Decision strings are the graded tokens.
ALPHA = 0.05


def closed_tickets(path: str = "data/clean/tickets.csv") -> pd.DataFrame:
    """
    Load tickets and keep only closed ones, in file order.

    A ticket is closed when resolution_hours is a non-empty string. Reading
    with dtype=str and keep_default_na=False stops pandas from turning blanks
    into NaN before that check, so the filter matches the brief's "non-empty"
    rule and preserves the row order later samples and the CLT draw from.
    created_at is parsed so weekday/weekend splits use the calendar day.
    """
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    df = df[df["resolution_hours"] != ""].copy()
    df["resolution_hours"] = df["resolution_hours"].astype(float)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df.reset_index(drop=True)


def _format_descriptive(metric: str, value: float) -> str:
    """
    Format one descriptives.csv value the way the acceptance table prints it.

    n stays an integer. mean, both standard deviations and skew use two
    decimal places, so the population sd is written 16.70 rather than 16.7.
    median, q1 and q3 use one decimal place (21.9, 14.9, 32.9). Rounding is
    applied before formatting so a value that is already x.x0 is not left
    as a longer float.
    """
    if metric == "n":
        return str(int(value))
    rounded = round(float(value), 2)
    if metric in {"median", "q1", "q3"}:
        return f"{rounded:.1f}"
    return f"{rounded:.2f}"


def write_descriptives(hours: pd.Series) -> None:
    """
    Write outputs/descriptives.csv (metric,value) for resolution_hours.

    std_sample divides by n − 1 (pandas ddof=1). std_population divides by n
    (ddof=0) and is the sigma used later for z-scores and the CLT standard
    error. skew is pandas' adjusted Fisher-Pearson skew, not SciPy's. q1 and
    q3 are the 0.25 and 0.75 quantiles (linear interpolation, the pandas
    default). The metric order is the order in the acceptance table.
    """
    rows = [
        ("n", int(hours.count())),
        ("mean", float(hours.mean())),
        ("median", float(hours.median())),
        ("std_sample", float(hours.std(ddof=1))),
        ("std_population", float(hours.std(ddof=0))),
        ("skew", float(hours.skew())),
        ("q1", float(hours.quantile(0.25))),
        ("q3", float(hours.quantile(0.75))),
    ]
    with open("outputs/descriptives.csv", "w", encoding="utf-8") as handle:
        handle.write("metric,value\n")
        for metric, value in rows:
            handle.write(f"{metric},{_format_descriptive(metric, value)}\n")
    print(pd.read_csv("outputs/descriptives.csv").to_string(index=False))


def write_outliers(hours: pd.Series) -> None:
    """
    Write outputs/outliers.csv (method,parameter,count).

    IQR rule: count of closed hours strictly above Q3 + k × IQR for
    k in {1.0, 1.5, 3.0}. The lower fence is not used; on this file no
    value falls below it, so the upper count is the whole outlier count.
    z-score rule: count of values whose absolute z-score exceeds 3, with
    z = (x − mean) / population standard deviation (divide by n, not n − 1).
    """
    q1 = hours.quantile(0.25)
    q3 = hours.quantile(0.75)
    iqr = q3 - q1
    rows = []
    for k in (1.0, 1.5, 3.0):
        fence = q3 + k * iqr
        rows.append({
            "method": "IQR",
            "parameter": k,
            "count": int((hours > fence).sum()),
        })
    sigma = hours.std(ddof=0)
    z = (hours - hours.mean()) / sigma
    rows.append({
        "method": "z-score",
        "parameter": 3,
        "count": int((z.abs() > 3).sum()),
    })
    pd.DataFrame(rows).to_csv("outputs/outliers.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def city_tvd(sample: pd.DataFrame, population: pd.DataFrame) -> float:
    """
    Total variation distance between the sample and population city shares.

    TVD = (1/2) × Σ |p_city − s_city| over every city that appears in either
    frame. A city missing from the sample contributes its full population
    share. The factor of one half makes the result lie between 0 and 1:
    0 means the city mix matches, 1 means the sample and population share
    no city.
    """
    pop_share = population["city"].value_counts(normalize=True)
    sample_share = sample["city"].value_counts(normalize=True)
    cities = sorted(set(pop_share.index) | set(sample_share.index))
    return 0.5 * sum(abs(pop_share.get(city, 0) - sample_share.get(city, 0)) for city in cities)


def write_sampling(df: pd.DataFrame) -> None:
    """
    Write outputs/sampling.csv (method,n,mean_error,city_tvd) for three designs.

    srs: df.sample(400, random_state=7), without replacement.
    stratified: within each city, sample a fraction 400/N with the same seed
    (groupby.sample). The fraction does not have to land on exactly 400 rows.
    convenience: the first 400 rows after sorting by city, then ticket_id,
    which over-represents the alphabetically first cities.
    mean_error is |sample mean − population mean| of resolution_hours.
    """
    pop_mean = df["resolution_hours"].mean()
    rows = []

    srs = df.sample(400, random_state=7)
    rows.append({
        "method": "srs",
        "n": len(srs),
        "mean_error": abs(srs["resolution_hours"].mean() - pop_mean),
        "city_tvd": city_tvd(srs, df),
    })

    stratified = df.groupby("city", group_keys=False).sample(
        frac=400 / len(df), random_state=7
    )
    rows.append({
        "method": "stratified",
        "n": len(stratified),
        "mean_error": abs(stratified["resolution_hours"].mean() - pop_mean),
        "city_tvd": city_tvd(stratified, df),
    })

    convenience = df.sort_values(["city", "ticket_id"]).head(400)
    rows.append({
        "method": "convenience",
        "n": len(convenience),
        "mean_error": abs(convenience["resolution_hours"].mean() - pop_mean),
        "city_tvd": city_tvd(convenience, df),
    })
    pd.DataFrame(rows).to_csv("outputs/sampling.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def write_clt(hours: np.ndarray) -> None:
    """
    Write outputs/clt.json from 500 with-replacement samples of size 50.

    The generator is np.random.default_rng(42). Each sample is
    rng.choice(values, size=50, replace=True) on the closed resolution hours
    in ticket-file order, and the loop (not one big draw) is what consumes
    the stream. empirical_sd_of_means is the sample standard deviation
    (ddof=1) of those 500 means. theoretical_se is the population standard
    deviation divided by √50. ratio is empirical / unrounded theoretical, so
    rounding the displayed theoretical_se to two decimals does not move it.
    Both skews are pandas skew(); the sampling distribution should be closer
    to symmetric than the raw hours.
    """
    rng = np.random.default_rng(42)
    means = np.array([
        rng.choice(hours, size=50, replace=True).mean() for _ in range(500)
    ])
    empirical_sd = float(means.std(ddof=1))
    # Population sigma, matching descriptives std_population, not the n−1 sd.
    theoretical_se = float(hours.std(ddof=0) / np.sqrt(50))
    payload = {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": round(theoretical_se, 2),
        "ratio": empirical_sd / theoretical_se,
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": float(pd.Series(hours).skew()),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(payload)


def _decision(p_value: float, alpha: float = ALPHA) -> str:
    """
    Turn a p-value into the graded decision token at the given alpha.

    reject_H0 when p < alpha, otherwise fail_to_reject_H0. The comparison
    is strict, which does not matter at these p-values but keeps the rule
    the same as a standard level-alpha test.
    """
    if p_value < alpha:
        return "reject_H0"
    return "fail_to_reject_H0"


def _t_row(test_id: str, description: str, statistic: float, df: int, p_value: float) -> dict:
    """
    One hypothesis_tests.csv row.

    The t (or F, or chi-square) statistic is stored to two decimal places so
    7.30 is not shortened to 7.3. The p-value is left at full precision:
    rounding it would turn the tiny T1/T4/T5 p-values into 0 and hide that
    they sit under the graded ceilings.
    """
    return {
        "test_id": test_id,
        "description": description,
        "statistic": f"{round(float(statistic), 2):.2f}",
        "df": int(df),
        "p_value": float(p_value),
        "decision": _decision(p_value),
    }


def write_hypothesis_tests(df: pd.DataFrame) -> None:
    """
    Write outputs/hypothesis_tests.csv for T1–T5 at alpha = 0.05.

    Columns: test_id, description, statistic, df, p_value, decision.
    t statistics are computed from their formulas with NumPy. SciPy supplies
    the t tail probabilities and the whole F and chi-square tests. The df
    column is a single number; for the ANOVA that number is the between-groups
    degrees of freedom (3), not the within-groups value.

    T1  one-sample, H0: mean resolution = 24 hours, two-sided.
        t = (mean − 24) / (s / √n) with s the sample sd (n − 1). df = n − 1.
    T2  weekday (Mon–Fri) vs weekend, H0: equal means.
        t = (mean_weekday − mean_weekend) / √(s1²/n1 + s2²/n2).
        This is the Welch standard error, but df is the pooled n1 + n2 − 2
        on purpose (not the Welch–Satterthwaite df).
    T3  paired, H0: mean(hours_before − hours_after) = 0 on the 30 agents.
        t = mean(d) / (s_d / √n), df = n − 1.
    T4  one-way ANOVA on the four metro cities, H0: equal means. SciPy's
        f_oneway supplies F and the p-value; df written is 3.
    T5  chi-square test of independence of city × channel on those same
        closed metro tickets. H0: channel mix does not depend on city.
        df = (cities − 1) × (channels − 1) = 6.
    Two-sided t p-values are 2 × P(T_df > |t|).
    """
    hours = df["resolution_hours"].to_numpy()
    n = len(hours)
    rows = []

    # T1 — one sample against the 24-hour promise.
    mean = hours.mean()
    s = hours.std(ddof=1)
    t1 = (mean - 24.0) / (s / np.sqrt(n))
    df1 = n - 1
    p1 = 2 * stats.t.sf(abs(t1), df1)
    rows.append(_t_row(
        "T1",
        "one-sample t: H0 mean resolution_hours is 24 hours (two-sided)",
        t1, df1, p1,
    ))

    # T2 — independent weekday vs weekend, Welch SE, pooled df.
    weekday = df.loc[df["created_at"].dt.day_of_week < 5, "resolution_hours"]
    weekend = df.loc[df["created_at"].dt.day_of_week >= 5, "resolution_hours"]
    n1, n2 = len(weekday), len(weekend)
    s1, s2 = weekday.std(ddof=1), weekend.std(ddof=1)
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    df2 = n1 + n2 - 2
    p2 = 2 * stats.t.sf(abs(float(t2)), df2)
    rows.append(_t_row(
        "T2",
        "two-sample t: H0 weekday mean equals weekend mean",
        t2, df2, p2,
    ))

    # T3 — paired difference on the same 30 agents.
    agents = pd.read_csv("data/agents.csv")
    diff = agents["hours_before"] - agents["hours_after"]
    n3 = len(diff)
    t3 = diff.mean() / (diff.std(ddof=1) / np.sqrt(n3))
    df3 = n3 - 1
    p3 = 2 * stats.t.sf(abs(float(t3)), df3)
    rows.append(_t_row(
        "T3",
        "paired t: H0 mean(hours_before - hours_after) is 0",
        t3, df3, p3,
    ))

    # T4 — four metro means. Record between-groups df only.
    metro = df[df["city"].isin(METRO)]
    groups = [metro.loc[metro["city"] == city, "resolution_hours"].to_numpy() for city in METRO]
    f4, p4 = stats.f_oneway(*groups)
    rows.append(_t_row(
        "T4",
        "one-way ANOVA: H0 equal mean resolution in four metro cities",
        f4, 3, p4,
    ))

    # T5 — city × channel counts. dof comes back from SciPy (expect 6).
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _expected = stats.chi2_contingency(table)
    rows.append(_t_row(
        "T5",
        "chi-square: H0 channel mix independent of metro city",
        chi2, int(dof), p5,
    ))

    pd.DataFrame(rows).to_csv("outputs/hypothesis_tests.csv", index=False)
    print(pd.read_csv("outputs/hypothesis_tests.csv").to_string(index=False))


def write_confidence_intervals(df: pd.DataFrame) -> None:
    """
    Write outputs/confidence_intervals.csv for the four metro cities.

    Columns: city, n, mean, ci_low, ci_high. Each interval is the 95%
    Student-t interval for that city's closed-ticket mean:
        mean ± t(0.975, n − 1) × s / √n
    with s the sample standard deviation (ddof=1). Cities are written in
    the METRO order Bengaluru, Delhi, Hyderabad, Mumbai.
    """
    rows = []
    for city in METRO:
        hrs = df.loc[df["city"] == city, "resolution_hours"]
        n = len(hrs)
        mean = float(hrs.mean())
        se = float(hrs.std(ddof=1) / np.sqrt(n))
        tcrit = float(stats.t.ppf(0.975, n - 1))
        rows.append({
            "city": city,
            "n": n,
            "mean": mean,
            "ci_low": mean - tcrit * se,
            "ci_high": mean + tcrit * se,
        })
    pd.DataFrame(rows).to_csv("outputs/confidence_intervals.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def write_error_rates(hours: np.ndarray) -> None:
    """
    Write outputs/error_rates.csv (true_mean,sample_size,rejection_rate).

    The population is the closed-ticket resolution hours, in file order,
    shifted so its mean equals true_mean (shape and spread stay the same).
    Each scenario builds a fresh np.random.default_rng(11) and runs 2,000
    studies. A study draws sample_size values with replacement and runs the
    one-sample test of H0: mean = 24, rejecting when |t| exceeds the 5%
    two-sided critical value t(0.975, n − 1). The t statistic uses the
    sample standard deviation (ddof=1). The rejection rate is the share of
    the 2,000 studies that reject. Scenarios, in order: (24, 40), (28, 40),
    (24, 160), (28, 160). At true_mean 24 this estimates Type I error; at
    28 it estimates power.
    """
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    rows = []
    for true_mean, sample_size in scenarios:
        shifted = hours - hours.mean() + true_mean
        rng = np.random.default_rng(11)
        tcrit = stats.t.ppf(0.975, sample_size - 1)
        rejects = 0
        for _ in range(2000):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            se = sample.std(ddof=1) / np.sqrt(sample_size)
            tstat = (sample.mean() - 24.0) / se
            if abs(tstat) > tcrit:
                rejects += 1
        rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejects / 2000.0,
        })
    pd.DataFrame(rows).to_csv("outputs/error_rates.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    """
    Run every Part C table from the closed-ticket file and the agents file.

    Hours passed into the CLT and the error-rate simulation are a NumPy
    array in the same order closed_tickets() returned, which is the row
    order of data/clean/tickets.csv after dropping open tickets.
    """
    os.makedirs("outputs", exist_ok=True)
    df = closed_tickets()
    hours = df["resolution_hours"]
    print("closed", len(df))
    write_descriptives(hours)
    write_outliers(hours)
    write_sampling(df)
    write_clt(hours.to_numpy())
    write_hypothesis_tests(df)
    write_confidence_intervals(df)
    write_error_rates(hours.to_numpy())


if __name__ == "__main__":
    main()
