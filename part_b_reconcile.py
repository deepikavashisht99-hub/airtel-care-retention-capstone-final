# SQLite ROUND() uses half-away-from-zero. pandas Series.round uses banker's
# rounding (half to even). On an exact half those rules differ by 0.01.
# q08 subscriber S1861 is the example in this data: September-to-October
# change is exactly -15.625, SQLite ROUND gives -15.63, and pandas gives
# -15.62. A literal abs(a - b) <= 0.01 fails on that pair because the
# subtraction is stored as 0.010000000000001563. The same is true of
# np.isclose(a, b, atol=0.01, rtol=0). Comparisons in this file therefore
# use abs(a - b) <= 0.01 + 1e-9, which is the same test as
# np.isclose(a, b, atol=0.01 + 1e-9, rtol=0).

"""
Part B — show that the SQL answers agree with pandas and with DuckDB.

How to run (from the repository root, after build_db.py and run_queries.py):

    python part_b_reconcile.py

Recomputes q02, q03, q05, q07 and q08 in pandas, and q07 in DuckDB, from the
clean files (not by reading the SQL result and echoing it). Writes:

    outputs/sql_pandas_reconciliation.csv
    outputs/q01_unpaged_rows.txt
    outputs/engine_comparison.csv
    outputs/subscriber_features.csv   (byte copy of outputs/sql_q09_features.csv)
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import sqlite3
import time

import duckdb
import pandas as pd

# Numeric agreement. The extra 1e-9 absorbs the binary residue of a 0.01 gap
# (see the comment at the top of this file). Do not "simplify" this to 0.01.
TOLERANCE = 0.01 + 1e-9

QUERY_NAMES = {
    "q02": "q02_plan_summary",
    "q03": "q03_plan_leftjoin",
    "q05": "q05_set_operations",
    "q07": "q07_top_per_city",
    "q08": "q08_usage_trend",
}


def connect(db_path: str = "data/care.db") -> sqlite3.Connection:
    """Open the care database with foreign keys on.

    This script only reads, but the project rule is that every connection
    turns the pragma on. A connection opened without it would still answer
    SELECT correctly; the pragma is here so a later edit that writes cannot
    quietly skip the constraint checks.
    """
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    enabled = connection.execute("PRAGMA foreign_keys").fetchone()
    if enabled is None or enabled[0] != 1:
        connection.close()
        raise RuntimeError("PRAGMA foreign_keys = ON did not take effect")
    return connection


def load_named_queries(path: str = "queries.sql") -> dict[str, str]:
    """Split queries.sql the same way run_queries.py does.

    The splitter is the line "^-- name: <identifier>$". Text before the first
    name is the file header and is discarded. Each statement is stripped of a
    trailing semicolon because pandas read_sql_query is given one statement.
    """
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    queries = {
        name: sql.strip().rstrip(";").strip()
        for name, sql in zip(parts[1::2], parts[2::2])
    }
    missing = [name for name in QUERY_NAMES.values() if name not in queries]
    if missing or "q01_filter" not in queries:
        raise RuntimeError(f"queries.sql is missing {missing or 'q01_filter'}")
    return queries


def read_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the clean extracts the SQL load was built from.

    pandas and DuckDB recompute from these frames, not from care.db, so a
    shared bug in the SQL cannot mark itself correct. Identifier columns are
    forced to str: a month like 2026-10 must stay text so the October filter
    matches, and subscriber ids stay zero-padded.
    Bookkeeping columns come along on the subscriber frame and are simply
    never referenced. autopay is still Yes/No here; none of the recomputed
    queries read it (the database copy is 1/0).
    """
    subscribers = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype={"subscriber_id": str, "plan_id": str, "city": str, "name": str},
    )
    plans = pd.read_csv(
        "data/plans.csv",
        dtype={"plan_id": str, "plan_name": str, "line": str},
    )
    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        dtype={"subscriber_id": str, "category": str, "agent_id": str, "ticket_id": str},
    )
    usage = pd.read_csv(
        "data/clean/monthly_usage.csv",
        dtype={"subscriber_id": str, "month": str},
    )
    return subscribers, plans, tickets, usage


def run_sql(connection: sqlite3.Connection, sql: str) -> pd.DataFrame:
    """Execute one SQLite statement and return a DataFrame.

    pandas is only the transport. The filter, join and window work happen
    inside SQLite, which is what the timing rows label as engine sqlite.
    """
    return pd.read_sql_query(sql, connection)


def pandas_plan_summary(subscribers: pd.DataFrame, plans: pd.DataFrame) -> pd.DataFrame:
    """Recompute q02: per-plan size, mean charge, and churn rate in percent.

    The inner merge drops a plan with no subscribers, which is how P08
    disappears. 100.0 * sum / count is real division, matching the SQL
    expression that would otherwise be integer arithmetic. Both averages are
    rounded to 2 decimals with pandas' half-to-even rule; a half that SQLite
    rounds the other way still passes the 0.01 tolerance.
    """
    joined = subscribers.merge(plans[["plan_id"]], on="plan_id", how="inner")
    grouped = joined.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churners=("churned", "sum"),
    )
    grouped["avg_charges_inr"] = grouped["avg_charges_inr"].round(2)
    grouped["churn_rate_pct"] = (100.0 * grouped["churners"] / grouped["subscribers"]).round(2)
    return grouped[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values(
        "plan_id", kind="mergesort"
    )


def pandas_plan_leftjoin(subscribers: pd.DataFrame, plans: pd.DataFrame) -> pd.DataFrame:
    """Recompute q03, including the plan nobody uses.

    A left merge leaves P08 with a missing count. fillna(0) is the pandas
    form of COUNT(subscriber_id), which ignores the unmatched NULL and
    therefore reports 0 rather than 1. Counting the merged frame with
    groupby.size() without that fill would do the COUNT(*) mistake.
    """
    counts = subscribers.groupby("plan_id").size().rename("subscribers")
    merged = plans[["plan_id", "plan_name"]].merge(
        counts, how="left", left_on="plan_id", right_index=True
    )
    merged["subscribers"] = merged["subscribers"].fillna(0).astype(int)
    return merged.sort_values("plan_id", kind="mergesort").reset_index(drop=True)


def pandas_set_operations(tickets: pd.DataFrame) -> pd.DataFrame:
    """Recompute q05 from two sets of DISTINCT subscriber ids.

    SQL applies DISTINCT on each side before UNION ALL, so a subscriber with
    several billing tickets counts once per side, and a subscriber in both
    categories counts twice in n_union_all. Adding the two set sizes is that
    number. It is not the number of ticket rows. n_billing_only is the
    set difference, which is what EXCEPT computes.
    """
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].unique())
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].unique())
    return pd.DataFrame(
        [
            {
                "n_union_all": len(billing) + len(router),
                "n_union": len(billing | router),
                "n_intersect": len(billing & router),
                "n_billing_only": len(billing - router),
            }
        ]
    )


def pandas_top_per_city(subscribers: pd.DataFrame) -> pd.DataFrame:
    """Recompute q07 with cumcount (row number) and rank.

    The frame is sorted by city, then charge descending, then subscriber_id
    ascending. cumcount walks that order, so it matches ROW_NUMBER, whose
    ORDER BY includes subscriber_id. rank(method='min') is SQL RANK and
    rank(method='dense') is DENSE_RANK; neither uses subscriber_id, so two
    subscribers on the same charge share a rank and the next rank skips
    (min) or does not (dense). That is the Jaipur pattern: row_num 3, rnk 3,
    dense_rnk 2. The city average is the mean of every subscriber in the
    city, computed before the top-3 cut, then rounded to 2 decimals.
    """
    frame = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    frame = frame.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    frame["row_num"] = frame.groupby("city", sort=False).cumcount() + 1
    frame["rnk"] = (
        frame.groupby("city", sort=False)["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    frame["dense_rnk"] = (
        frame.groupby("city", sort=False)["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    frame["city_avg_charges_inr"] = (
        frame.groupby("city", sort=False)["monthly_charges_inr"].transform("mean").round(2)
    )
    top = frame.loc[frame["row_num"] <= 3].copy()
    columns = [
        "city",
        "subscriber_id",
        "monthly_charges_inr",
        "row_num",
        "rnk",
        "dense_rnk",
        "city_avg_charges_inr",
    ]
    return top[columns].sort_values(["city", "row_num"], kind="mergesort").reset_index(drop=True)


def pandas_usage_trend(usage: pd.DataFrame) -> pd.DataFrame:
    """Recompute q08: October level, September lag, percent change, 3-month mean.

    Rows are ordered by subscriber and month so shift(1) is September when
    the kept row is October, and rolling(3) covers August through October.
    The two rounded columns use Series.round, which is banker's rounding.
    That is why S1861's usage_change_pct is -15.62 here and -15.63 in SQLite
    even though both started from -15.625. The comparison allows that 0.01.
    """
    ordered = usage.sort_values(["subscriber_id", "month"], kind="mergesort").copy()
    grouped = ordered.groupby("subscriber_id", sort=False)["data_gb"]
    ordered["usage_sep_gb"] = grouped.shift(1)
    ordered["usage_3m_avg_gb"] = grouped.transform(lambda series: series.rolling(3).mean())
    october = ordered.loc[ordered["month"] == "2026-10"].copy()
    october["usage_change_pct"] = (
        100.0 * (october["data_gb"] - october["usage_sep_gb"]) / october["usage_sep_gb"]
    ).round(2)
    october["usage_3m_avg_gb"] = october["usage_3m_avg_gb"].round(2)
    october = october.rename(columns={"data_gb": "usage_oct_gb"})
    columns = [
        "subscriber_id",
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]
    return october[columns].sort_values("subscriber_id", kind="mergesort").reset_index(drop=True)


def duckdb_top_per_city(subscribers: pd.DataFrame) -> pd.DataFrame:
    """Recompute q07 in DuckDB with the same window functions as the SQL.

    duckdb.sql finds the DataFrame because the parameter is named subscribers,
    which is the table name in the statement. The window definitions match
    queries.sql, including the subscriber_id tie break on ROW_NUMBER only.
    ROUND on the city average follows the SQL so the two engines are asked
    the same question; a half-rounding gap of 0.01 still counts as a match.
    """
    return duckdb.sql(
        """
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            city_avg_charges_inr
        FROM (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC, subscriber_id ASC
                ) AS row_num,
                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rnk,
                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2)
                    AS city_avg_charges_inr
            FROM subscribers
        ) AS ranked
        WHERE row_num <= 3
        ORDER BY city, row_num
        """
    ).df()


def duckdb_usage_trend(monthly_usage: pd.DataFrame) -> pd.DataFrame:
    """Recompute q08 in DuckDB. Used for the timing row, not the match file.

    The statement is the q08 window: LAG for September, a 3-row moving
    average, then the October slice. It is timed beside SQLite and pandas
    so engine_comparison.csv has both queries on all three engines. The
    reconciliation file itself only asks DuckDB about q07.
    """
    return duckdb.sql(
        """
        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            prev_gb AS usage_sep_gb,
            ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
            ROUND(avg_3m, 2) AS usage_3m_avg_gb
        FROM (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS prev_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS avg_3m
            FROM monthly_usage
        ) AS windowed
        WHERE month = '2026-10'
        ORDER BY subscriber_id
        """
    ).df()


def is_numeric_column(series: pd.Series) -> bool:
    """True when the series is numeric or its non-missing values all convert.

    Plan ids like P01 must not take the numeric path: to_numeric would turn
    them into NaN and every row would look missing. A column counts as numeric
    when every value that is present survives pd.to_numeric. Ranks that arrive
    as integers from one engine and floats from another still count.
    """
    if pd.api.types.is_numeric_dtype(series):
        return True
    converted = pd.to_numeric(series, errors="coerce")
    present = series.notna()
    if not bool(present.any()):
        return False
    return bool(converted[present].notna().all())


def compare_frames(
    sql_df: pd.DataFrame,
    other_df: pd.DataFrame,
    sort_cols: list[str],
) -> tuple[bool, str]:
    """Compare two results. Numbers within TOLERANCE; everything else exact.

    Rows are aligned on sort_cols so a different physical order is not a
    mismatch. Numeric columns use abs(a - b) <= 0.01 + 1e-9. Missing values
    match only other missing values, so a NULL that one engine turned into 0
    fails. Text columns are compared as strings. The returned detail is empty
    on success and names the first disagreeing cell otherwise.
    """
    if len(sql_df) != len(other_df):
        return False, f"row count {len(sql_df)} vs {len(other_df)}"
    if set(sql_df.columns) != set(other_df.columns):
        return False, f"columns {list(sql_df.columns)} vs {list(other_df.columns)}"

    left = sql_df.reset_index(drop=True)
    right = other_df[list(sql_df.columns)].reset_index(drop=True)
    if sort_cols:
        left = left.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
        right = right.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    for column in left.columns:
        if is_numeric_column(left[column]) or is_numeric_column(right[column]):
            a = pd.to_numeric(left[column], errors="coerce")
            b = pd.to_numeric(right[column], errors="coerce")
            both_missing = a.isna() & b.isna()
            one_missing = a.isna() ^ b.isna()
            if bool(one_missing.any()):
                index = int(one_missing.idxmax())
                return False, f"{column} row {index}: missing on one side only"
            gap = (a - b).abs()
            # both_missing gaps are NaN; those rows are already accepted.
            too_far = (gap > TOLERANCE) & ~both_missing
            if bool(too_far.any()):
                index = int(too_far.idxmax())
                return False, f"{column} row {index}: {a.iloc[index]} vs {b.iloc[index]}"
        else:
            a_text = left[column].fillna("").astype(str)
            b_text = right[column].fillna("").astype(str)
            differ = a_text != b_text
            if bool(differ.any()):
                index = int(differ.idxmax())
                return False, f"{column} row {index}: {a_text.iloc[index]!r} vs {b_text.iloc[index]!r}"
    return True, ""


def timed(func):
    """Run func and return (result, seconds).

    perf_counter is monotonic, so a clock step cannot make a duration
    negative. The seconds land in engine_comparison.csv and are not checked
    against a reference; they only need to be the time of that one call.
    """
    start = time.perf_counter()
    result = func()
    return result, time.perf_counter() - start


def sql_without_comments(sql: str) -> str:
    """Drop ``--`` comments so a comment cannot be mistaken for a clause.

    q01's header mentions the paging clause in prose. A search for the word
    LIMIT on the raw text would then look like the clause was still present
    after it had been removed from the statement.
    """
    return re.sub(r"--.*?$", "", sql, flags=re.M)


def write_q01_unpaged(connection: sqlite3.Connection, q01_sql: str, path: str) -> int:
    """Run the q01 filter with LIMIT and OFFSET removed, and write the row count.

    The paged query returns 10 rows (positions 6 through 15). The acceptance
    also wants the size of the full filter, which is 31, as the only line of
    outputs/q01_unpaged_rows.txt. The LIMIT clause is stripped from the SQL
    text so the predicate cannot drift from queries.sql. Comments are ignored
    when checking that the clause is gone, because the query header discusses
    paging in words.
    """
    unpaged = re.sub(r"(?is)\blimit\s+\d+\s+offset\s+\d+\s*$", "", q01_sql).strip()
    if re.search(r"(?i)\blimit\s+\d+", sql_without_comments(unpaged)):
        raise RuntimeError("q01 unpaged SQL still contains a LIMIT clause")
    count = int(run_sql(connection, unpaged).shape[0])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"{count}\n")
    return count


def write_reconciliation(rows: list[dict[str, object]], path: str) -> None:
    """Write outputs/sql_pandas_reconciliation.csv.

    Six rows: pandas for q02, q03, q05, q07, q08, then DuckDB for q07.
    match is the lowercase word true or false. rows_sql is the SQLite result
    length and rows_other is the other engine's length; they are recorded
    even when match is false so a length bug is visible in the file.
    """
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query", "engine", "rows_sql", "rows_other", "match"],
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "query": row["query"],
                    "engine": row["engine"],
                    "rows_sql": row["rows_sql"],
                    "rows_other": row["rows_other"],
                    "match": "true" if row["match"] else "false",
                }
            )


def write_engine_comparison(rows: list[tuple[str, str, float]], path: str) -> None:
    """Write outputs/engine_comparison.csv with columns engine,query,seconds.

    Six rows cover q07 and q08 on SQLite, pandas and DuckDB. The duration is
    written with six decimal places so a sub-millisecond run is not stored
    as 0. The values are informational and are not compared with a reference.
    """
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["engine", "query", "seconds"])
        for engine, query, seconds in rows:
            writer.writerow([engine, query, f"{seconds:.6f}"])


def copy_feature_table(
    source: str = "outputs/sql_q09_features.csv",
    destination: str = "outputs/subscriber_features.csv",
) -> None:
    """Copy the q09 SQL output to the path Part D reads.

    run_queries.py names its file after the query (sql_q09_features.csv).
    Part D is specified to open outputs/subscriber_features.csv. A byte copy
    keeps the rounding, the NULL cells and the subscriber_id order exactly
    as SQLite wrote them. Re-running the query here could format a float
    differently and move a later split.
    """
    if not os.path.exists(source):
        raise FileNotFoundError(
            f"{source} is missing; run python run_queries.py before part_b_reconcile.py"
        )
    shutil.copyfile(source, destination)


def main() -> None:
    """Reconcile the engines, record timings, and publish the feature table.

    DuckDB is warmed with a one-row query before the clock starts so the
    q07 timing measures the window query rather than process startup. The
    SQL side of each comparison is executed from queries.sql, so the frames
    being compared are the statements run_queries.py wrote to
    outputs/sql_*.csv.
    """
    os.makedirs("outputs", exist_ok=True)
    queries = load_named_queries()
    subscribers, plans, tickets, usage = read_sources()
    connection = connect()
    try:
        q01_count = write_q01_unpaged(connection, queries["q01_filter"], "outputs/q01_unpaged_rows.txt")

        sql_q02 = run_sql(connection, queries["q02_plan_summary"])
        sql_q03 = run_sql(connection, queries["q03_plan_leftjoin"])
        sql_q05 = run_sql(connection, queries["q05_set_operations"])

        sql_q07, sqlite_q07_seconds = timed(lambda: run_sql(connection, queries["q07_top_per_city"]))
        sql_q08, sqlite_q08_seconds = timed(lambda: run_sql(connection, queries["q08_usage_trend"]))
    finally:
        connection.close()

    pandas_q02 = pandas_plan_summary(subscribers, plans)
    pandas_q03 = pandas_plan_leftjoin(subscribers, plans)
    pandas_q05 = pandas_set_operations(tickets)
    pandas_q07, pandas_q07_seconds = timed(lambda: pandas_top_per_city(subscribers))
    pandas_q08, pandas_q08_seconds = timed(lambda: pandas_usage_trend(usage))

    # Touch DuckDB once so the timed calls are not dominated by first-use setup.
    duckdb.sql("SELECT 1 AS ready").df()
    duck_q07, duck_q07_seconds = timed(lambda: duckdb_top_per_city(subscribers))
    _duck_q08, duck_q08_seconds = timed(lambda: duckdb_usage_trend(usage))

    comparisons = [
        ("q02_plan_summary", "pandas", sql_q02, pandas_q02, ["plan_id"]),
        ("q03_plan_leftjoin", "pandas", sql_q03, pandas_q03, ["plan_id"]),
        ("q05_set_operations", "pandas", sql_q05, pandas_q05, []),
        ("q07_top_per_city", "pandas", sql_q07, pandas_q07, ["city", "subscriber_id"]),
        ("q08_usage_trend", "pandas", sql_q08, pandas_q08, ["subscriber_id"]),
        ("q07_top_per_city", "duckdb", sql_q07, duck_q07, ["city", "subscriber_id"]),
    ]
    reconciliation: list[dict[str, object]] = []
    for query, engine, sql_df, other_df, keys in comparisons:
        match, detail = compare_frames(sql_df, other_df, keys)
        if not match:
            print(f"MISMATCH {query} {engine}: {detail}")
        reconciliation.append(
            {
                "query": query,
                "engine": engine,
                "rows_sql": len(sql_df),
                "rows_other": len(other_df),
                "match": match,
            }
        )

    write_reconciliation(reconciliation, "outputs/sql_pandas_reconciliation.csv")
    write_engine_comparison(
        [
            ("sqlite", "q07_top_per_city", sqlite_q07_seconds),
            ("sqlite", "q08_usage_trend", sqlite_q08_seconds),
            ("pandas", "q07_top_per_city", pandas_q07_seconds),
            ("pandas", "q08_usage_trend", pandas_q08_seconds),
            ("duckdb", "q07_top_per_city", duck_q07_seconds),
            ("duckdb", "q08_usage_trend", duck_q08_seconds),
        ],
        "outputs/engine_comparison.csv",
    )
    copy_feature_table()

    print(f"q01 unpaged {q01_count}")
    print(pd.read_csv("outputs/sql_pandas_reconciliation.csv").to_string(index=False))
    print(pd.read_csv("outputs/engine_comparison.csv").to_string(index=False))
    if not all(row["match"] for row in reconciliation):
        raise SystemExit("one or more engine comparisons did not match")


if __name__ == "__main__":
    main()
