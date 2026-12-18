"""
Part B — build data/care.db from schema.sql and the clean extracts.

How to run (from the repository root, after Part A):

    python build_db.py

The database is recreated on every run. Bookkeeping columns from cleaning
(*_imputed, billing_mismatch, signup_date_invalid) are not loaded. autopay
is stored as 1 for Yes and 0 for No. Every connection turns foreign keys on.

After the load, six probes try to break the constraints. Each probe is rolled
back, so outputs/db_counts.csv still shows the loaded sizes.
"""

from __future__ import annotations

import csv
import os
import sqlite3

import pandas as pd

# Count file order matches the brief: plans, subscribers, agents, tickets, usage.
# Creation order is different (agents before subscribers) because of foreign keys.
COUNT_TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]

# Columns copied from data/clean/subscribers.csv. country is absent on purpose:
# the table default ('India') fills it. The *_imputed flags and the two audit
# booleans stay in the CSV and out of the database.
SUBSCRIBER_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
]


def connect(db_path: str) -> sqlite3.Connection:
    """Open a connection with foreign keys enforced, and prove the pragma stuck.

    SQLite ships with foreign keys disabled. The setting is per connection:
    a second connect() to the same file would not inherit it, so every open
    in this script goes through here rather than sqlite3.connect directly.
    The pragma has to run outside a transaction. Calling it later, from inside
    executescript()'s transaction, would silently do nothing.
    """
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    enabled = connection.execute("PRAGMA foreign_keys").fetchone()
    if enabled is None or enabled[0] != 1:
        connection.close()
        raise RuntimeError("PRAGMA foreign_keys = ON did not take effect")
    return connection


def blank_to_none(value: object) -> str | None:
    """Convert an empty CSV cell to SQL NULL; keep every other value as text.

    signup_date and cancellation_reason are the subscriber columns allowed to
    be NULL. pandas reads a blank cell as NaN (or as "" when default NA
    detection is off). Both mean "no value". A real cancellation reason is
    returned unchanged, stripped only of surrounding whitespace that cleaning
    already collapsed.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        # Non-scalar objects are not cells we store; treat them as absent.
        return None
    text = str(value).strip()
    if text == "":
        return None
    return text


def as_text(value: object) -> str:
    """Require a non-blank text cell and return it as a Python str.

    Identifiers and names are NOT NULL. Raising here names the bad value;
    SQLite would only say NOT NULL constraint failed after the insert started.
    Phone numbers are read as strings so a 10-digit value cannot be reshaped
    by floating-point formatting.
    """
    text = blank_to_none(value)
    if text is None:
        raise ValueError(f"required text value is blank: {value!r}")
    return text


def autopay_bit(value: object) -> int:
    """Map the clean-file autopay flag onto the integer stored in the database.

    The CSV keeps the words Yes and No because that is how the source system
    exports the field. The table stores INTEGER 1 and 0 so later SQL can sum
    the flag. Any other token is a cleaning failure and is rejected rather
    than silently stored as 0.
    """
    text = as_text(value)
    if text == "Yes":
        return 1
    if text == "No":
        return 0
    raise ValueError(f"autopay must be Yes or No, got {value!r}")


def hours_or_none(value: object) -> float | None:
    """Store a closed ticket's hours as float, and an open ticket as NULL.

    Part A writes an empty resolution_hours for the 76 tickets that are still
    open. Those cells are the one ticket column that may be NULL. A present
    value is cast with float() so numpy scalars do not reach sqlite3, which
    rejects some numpy types at bind time.
    """
    if blank_to_none(value) is None:
        return None
    return float(value)  # type: ignore[arg-type]


def require_present(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    """Fail fast when a NOT NULL source column has a blank cell.

    The database would reject the row, but the IntegrityError would not say
    which file the blank came from. Counting blanks here points at the column
    before any insert is attempted.
    """
    for column in columns:
        series = frame[column]
        missing = series.isna() | (series.astype(str).str.strip() == "")
        count = int(missing.sum())
        if count:
            raise ValueError(f"{label}.{column} has {count} blank values")


def create_schema(connection: sqlite3.Connection, schema_path: str = "schema.sql") -> None:
    """Apply schema.sql, then turn foreign keys back on for this connection.

    executescript() commits and runs the whole file as one transaction. A
    foreign-key pragma inside that transaction would not take effect, which
    is why the pragma is repeated after the script returns, once the
    connection is back in autocommit mode.
    """
    script = open(schema_path, encoding="utf-8").read()
    connection.executescript(script)
    connection.execute("PRAGMA foreign_keys = ON")
    enabled = connection.execute("PRAGMA foreign_keys").fetchone()
    if enabled is None or enabled[0] != 1:
        raise RuntimeError("foreign keys were lost while applying schema.sql")


def load_plans(connection: sqlite3.Connection, path: str = "data/plans.csv") -> None:
    """Load the plan catalogue, including retired plan P08.

    P08 has no subscribers. It is still inserted because q03 left-joins from
    plans and expects that plan to appear with a subscriber count of 0.
    plans is loaded first: subscribers.plan_id cannot refer to a missing plan
    while foreign keys are on.
    """
    frame = pd.read_csv(path, dtype={"plan_id": str, "plan_name": str, "line": str})
    require_present(frame, ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"], "plans")
    rows = [
        (
            as_text(rec["plan_id"]),
            as_text(rec["plan_name"]),
            as_text(rec["line"]),
            int(rec["monthly_price_inr"]),
            int(rec["data_cap_gb"]),
        )
        for rec in frame.to_dict("records")
    ]
    connection.executemany(
        """
        INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )


def load_agents(connection: sqlite3.Connection, path: str = "data/agents.csv") -> None:
    """Load every agent, including A30 who never handled a ticket.

    tickets.agent_id references agents, so this table is loaded before tickets.
    Leaving A30 out would make q04's "idle agent" answer empty instead of
    Anita Gupta. hours_before and hours_after are the pre/post training averages
    used later in Part C; they are stored as given.
    """
    frame = pd.read_csv(path, dtype={"agent_id": str, "agent_name": str, "city": str})
    require_present(
        frame,
        ["agent_id", "agent_name", "city", "hours_before", "hours_after"],
        "agents",
    )
    rows = [
        (
            as_text(rec["agent_id"]),
            as_text(rec["agent_name"]),
            as_text(rec["city"]),
            float(rec["hours_before"]),
            float(rec["hours_after"]),
        )
        for rec in frame.to_dict("records")
    ]
    connection.executemany(
        """
        INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after)
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )


def load_subscribers(connection: sqlite3.Connection, path: str = "data/clean/subscribers.csv") -> None:
    """Load clean subscribers, leaving bookkeeping columns and country out.

    The clean file has 19 columns. The five audit flags (three *_imputed
    columns, billing_mismatch, signup_date_invalid) describe how the row was
    repaired; they are not attributes of the account and are not inserted.
    country is omitted so the DEFAULT 'India' fills it for every loaded row.
    support_calls_30d is inserted from the file (its DEFAULT 0 is what the
    later probe checks, by inserting a row that does not mention the column).
    Blank signup dates and blank cancellation reasons become NULL.
    """
    frame = pd.read_csv(
        path,
        dtype={
            "subscriber_id": str,
            "name": str,
            "phone": str,
            "city": str,
            "plan_id": str,
            "contract": str,
            "autopay": str,
            "signup_date": str,
            "cancellation_reason": str,
        },
    )
    required = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "retention_offer_declined",
        "churned",
    ]
    require_present(frame, required, "subscribers")
    rows = []
    for rec in frame[SUBSCRIBER_COLUMNS].to_dict("records"):
        rows.append(
            (
                as_text(rec["subscriber_id"]),
                as_text(rec["name"]),
                as_text(rec["phone"]),
                as_text(rec["city"]),
                as_text(rec["plan_id"]),
                as_text(rec["contract"]),
                int(rec["tenure_months"]),
                float(rec["monthly_charges_inr"]),
                int(rec["support_calls_30d"]),
                autopay_bit(rec["autopay"]),
                blank_to_none(rec["signup_date"]),
                blank_to_none(rec["cancellation_reason"]),
                int(rec["retention_offer_declined"]),
                int(rec["churned"]),
            )
        )
    connection.executemany(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract, tenure_months,
            monthly_charges_inr, support_calls_30d, autopay, signup_date,
            cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def load_tickets(connection: sqlite3.Connection, path: str = "data/clean/tickets.csv") -> None:
    """Load clean tickets. Open tickets keep a NULL resolution time.

    Part A already dropped tickets whose subscriber is not in the clean table,
    so the subscriber foreign key should accept every row. agent_id is likewise
    restricted to agents that exist. The text column is required: an empty
    complaint is not a ticket we can store under the NOT NULL rule.
    """
    frame = pd.read_csv(
        path,
        dtype={
            "ticket_id": str,
            "subscriber_id": str,
            "created_at": str,
            "category": str,
            "channel": str,
            "priority": str,
            "city": str,
            "agent_id": str,
            "text": str,
        },
    )
    require_present(
        frame,
        [
            "ticket_id",
            "subscriber_id",
            "created_at",
            "category",
            "channel",
            "priority",
            "city",
            "agent_id",
            "text",
        ],
        "tickets",
    )
    rows = [
        (
            as_text(rec["ticket_id"]),
            as_text(rec["subscriber_id"]),
            as_text(rec["created_at"]),
            as_text(rec["category"]),
            as_text(rec["channel"]),
            as_text(rec["priority"]),
            as_text(rec["city"]),
            as_text(rec["agent_id"]),
            hours_or_none(rec["resolution_hours"]),
            as_text(rec["text"]),
        )
        for rec in frame.to_dict("records")
    ]
    connection.executemany(
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel, priority,
            city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def load_monthly_usage(connection: sqlite3.Connection, path: str = "data/clean/monthly_usage.csv") -> None:
    """Load monthly usage. The primary key is (subscriber_id, month).

    Part A already removed usage rows for rejected subscribers, so the foreign
    key to subscribers accepts the file as it stands. data_gb is NOT NULL:
    a month with no reading is a missing row, not a NULL measurement.
    """
    frame = pd.read_csv(path, dtype={"subscriber_id": str, "month": str})
    require_present(frame, ["subscriber_id", "month", "data_gb"], "monthly_usage")
    rows = [
        (as_text(rec["subscriber_id"]), as_text(rec["month"]), float(rec["data_gb"]))
        for rec in frame.to_dict("records")
    ]
    connection.executemany(
        """
        INSERT INTO monthly_usage (subscriber_id, month, data_gb)
        VALUES (?, ?, ?)
        """,
        rows,
    )


def table_counts(connection: sqlite3.Connection) -> list[tuple[str, int]]:
    """Return (table, rows) for the five published tables, in brief order.

    The names are a fixed whitelist, not external input, so interpolating
    them into SQL cannot change which table is counted. int() strips any
    numpy/sqlite wrapper so the CSV writer emits a plain integer.
    """
    counts: list[tuple[str, int]] = []
    for name in COUNT_TABLES:
        row = connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()
        if row is None:
            raise RuntimeError(f"count query returned nothing for {name}")
        counts.append((name, int(row[0])))
    return counts


def write_db_counts(counts: list[tuple[str, int]], path: str = "outputs/db_counts.csv") -> None:
    """Write outputs/db_counts.csv with columns table,rows.

    lineterminator is set to \\n so the file matches the other outputs pandas
    writes. The csv module would otherwise use \\r\\n even on Linux.
    """
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["table", "rows"])
        writer.writerows(counts)


def attempt_insert(
    connection: sqlite3.Connection,
    sql: str,
    params: tuple[object, ...],
) -> tuple[bool, str]:
    """Run one INSERT and always undo it. Return (raised, message).

    A successful insert is rolled back just like a rejected one, so a probe
    cannot change the loaded row counts. rollback() covers the whole current
    transaction, which is why main() commits the load before the first probe.
    After IntegrityError the statement is undone but the transaction may still
    be open; rollback() clears that state so the next probe starts clean.
    The message is SQLite's own text (str of IntegrityError), which is what
    the acceptance checks look inside.
    """
    try:
        connection.execute(sql, params)
    except sqlite3.IntegrityError as exc:
        connection.rollback()
        return True, str(exc)
    connection.rollback()
    return False, ""


def probe_subscriber(
    connection: sqlite3.Connection,
    **overrides: object,
) -> tuple[bool, str]:
    """Insert one subscriber built from a valid base row, with fields overridden.

    The base row satisfies every constraint (real plan, fresh id, fresh phone).
    Each failing probe overrides exactly one field, so the IntegrityError that
    comes back is the constraint that probe is meant to demonstrate and not a
    different one that happened to fail first.
    """
    row: dict[str, object] = {
        "subscriber_id": "S9001",
        "name": "Constraint Probe",
        "phone": "9000000001",
        "city": "Delhi",
        "plan_id": "P01",
        "contract": "month-to-month",
        "tenure_months": 1,
        "monthly_charges_inr": 299,
        "support_calls_30d": 0,
        "autopay": 0,
        "signup_date": None,
        "cancellation_reason": None,
        "retention_offer_declined": 0,
        "churned": 0,
        "country": "India",
    }
    row.update(overrides)
    columns = list(row.keys())
    sql = (
        f"INSERT INTO subscribers ({', '.join(columns)}) "
        f"VALUES ({', '.join(['?'] * len(columns))})"
    )
    params = tuple(row[column] for column in columns)
    return attempt_insert(connection, sql, params)


def probe_defaults(connection: sqlite3.Connection) -> tuple[bool, str]:
    """Insert a subscriber without country or support_calls_30d and read them back.

    Those two columns are omitted from the INSERT list, which is the only way
    a DEFAULT fires. Naming them and passing NULL would override the default
    and, for country, would also fail NOT NULL. The read happens before the
    rollback so we can see India and 0. raised is false because this insert
    is supposed to succeed. The message format is fixed by the brief:
    country=India;support_calls_30d=0.
    """
    sql = """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, autopay,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    params = (
        "S9005",
        "Default Probe",
        "9000000005",
        "Delhi",
        "P01",
        "month-to-month",
        1,
        299,
        0,
        0,
        0,
    )
    try:
        connection.execute(sql, params)
    except sqlite3.IntegrityError as exc:
        connection.rollback()
        return True, str(exc)
    found = connection.execute(
        """
        SELECT country, support_calls_30d
        FROM subscribers
        WHERE subscriber_id = ?
        """,
        ("S9005",),
    ).fetchone()
    connection.rollback()
    if found is None:
        return False, "defaults row was not visible before rollback"
    country, calls = found
    shown_calls = "None" if calls is None else str(int(calls))
    return False, f"country={country};support_calls_30d={shown_calls}"


def run_constraint_tests(connection: sqlite3.Connection) -> list[tuple[str, bool, str]]:
    """Run the five rejected inserts and the defaults probe, in brief order.

    fk_unknown_plan: plan P99 is not in plans.
    pk_duplicate: S0001 is already loaded; the phone is new so the failure is
    the primary key and not the phone unique constraint.
    unique_phone: reuses S0001's phone on a fresh subscriber id.
    not_null_name: name is NULL; every other column is valid.
    fk_unknown_subscriber: ticket T9001 points at subscriber S9999, with a real
    agent so the foreign key that fires is the subscriber one.
    defaults: see probe_defaults().
    """
    existing_phone = connection.execute(
        "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'"
    ).fetchone()
    if existing_phone is None:
        raise RuntimeError("S0001 is missing; the load did not keep the clean subscribers")
    phone = existing_phone[0]

    results: list[tuple[str, bool, str]] = []
    results.append(
        (
            "fk_unknown_plan",
            *probe_subscriber(
                connection,
                subscriber_id="S9001",
                phone="9000000001",
                plan_id="P99",
            ),
        )
    )
    results.append(
        (
            "pk_duplicate",
            *probe_subscriber(
                connection,
                subscriber_id="S0001",
                phone="9000000002",
            ),
        )
    )
    results.append(
        (
            "unique_phone",
            *probe_subscriber(
                connection,
                subscriber_id="S9003",
                phone=phone,
            ),
        )
    )
    results.append(
        (
            "not_null_name",
            *probe_subscriber(
                connection,
                subscriber_id="S9004",
                phone="9000000004",
                name=None,
            ),
        )
    )
    raised, message = attempt_insert(
        connection,
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel, priority,
            city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "T9001",
            "S9999",
            "2026-08-02T08:00:00",
            "billing",
            "call",
            "Low",
            "Delhi",
            "A01",
            None,
            "constraint probe",
        ),
    )
    results.append(("fk_unknown_subscriber", raised, message))
    results.append(("defaults", *probe_defaults(connection)))
    return results


def write_constraint_tests(
    results: list[tuple[str, bool, str]],
    path: str = "outputs/constraint_tests.csv",
) -> None:
    """Write outputs/constraint_tests.csv with columns test,raised,message.

    raised is the lowercase words true and false, matching the brief's
    wording. The message is whatever SQLite (or the defaults read-back)
    produced, unedited.
    """
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["test", "raised", "message"])
        for name, raised, message in results:
            writer.writerow([name, "true" if raised else "false", message])


def check_constraint_results(results: list[tuple[str, bool, str]]) -> None:
    """Raise if a probe did not fail, or fail, the way the brief requires.

    The five constraint names must have raised true, and the message must
    contain the SQLite text the acceptance lists. The defaults probe must
    have raised false and must have read the two defaults back exactly.
    This runs after the CSV is written so a failure still leaves the file
    available to inspect.
    """
    expected = {
        "fk_unknown_plan": "FOREIGN KEY constraint failed",
        "pk_duplicate": "UNIQUE constraint failed: subscribers.subscriber_id",
        "unique_phone": "UNIQUE constraint failed: subscribers.phone",
        "not_null_name": "NOT NULL constraint failed: subscribers.name",
        "fk_unknown_subscriber": "FOREIGN KEY constraint failed",
    }
    for name, raised, message in results:
        if name == "defaults":
            if raised or message != "country=India;support_calls_30d=0":
                raise RuntimeError(f"defaults probe unexpected: raised={raised} message={message}")
            continue
        snippet = expected[name]
        if not raised or snippet not in message:
            raise RuntimeError(f"{name} unexpected: raised={raised} message={message}")


def recreate_database(db_path: str = "data/care.db") -> sqlite3.Connection:
    """Delete any previous care.db and return a fresh connection.

    Rebuilding from an empty file avoids leftover rows when the script is
    re-run. The parent directory is created for a checkout that has not
    made data/ yet; generate_data.py normally has already done so.
    """
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)
    return connect(db_path)


def main() -> None:
    """Load the five tables, probe the constraints, and write both CSV reports.

    Parents are inserted before children (plans and agents, then subscribers,
    then tickets and usage) so the foreign keys can be checked on the way in.
    The load is committed before the probes. Each probe calls rollback(), and
    rollback undoes every uncommitted change on this connection: without the
    commit, rolling back the defaults insert would also wipe the load.
    Counts are taken after the probes. They must equal the counts taken just
    after the commit; that is the check that every probe was undone.
    """
    os.makedirs("outputs", exist_ok=True)
    connection = recreate_database()
    try:
        create_schema(connection)
        load_plans(connection)
        load_agents(connection)
        load_subscribers(connection)
        load_tickets(connection)
        load_monthly_usage(connection)
        connection.commit()

        loaded = table_counts(connection)
        results = run_constraint_tests(connection)
        write_constraint_tests(results)
        check_constraint_results(results)

        after = table_counts(connection)
        if after != loaded:
            raise RuntimeError(f"constraint probes changed row counts: {loaded} -> {after}")
        write_db_counts(after)
    finally:
        connection.close()

    for table, rows in after:
        print(f"{table} {rows}")
    for name, raised, message in results:
        print(f"{name} raised={raised} {message}")


if __name__ == "__main__":
    main()
