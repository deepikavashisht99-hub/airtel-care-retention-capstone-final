-- Care and retention database for Part B.
--
-- build_db.py applies this file, then loads plans, agents, and the three
-- clean extracts. SQLite does not enforce FOREIGN KEY declarations unless
-- the connection has run PRAGMA foreign_keys = ON. That pragma is executed
-- in build_db.py, not here: executescript() wraps this file in one
-- transaction, and a PRAGMA issued inside that transaction has no effect.
--
-- NOT NULL is declared on every column except the three the brief leaves
-- open: subscribers.signup_date (18 unreadable dates), subscribers.cancellation_reason
-- (most subscribers never cancelled), and tickets.resolution_hours (open tickets).
-- A TEXT PRIMARY KEY does not itself imply NOT NULL in SQLite, so the key
-- columns say NOT NULL as well.

DROP TABLE IF EXISTS monthly_usage;
DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS agents;
DROP TABLE IF EXISTS plans;

-- Eight plans. P08 (Legacy Fibre 399) is retired and has no subscribers.
-- It still has to live here so the q03 left join can count it as zero.
-- plan_name is UNIQUE so two rows cannot share a commercial name.
CREATE TABLE plans (
    plan_id TEXT NOT NULL PRIMARY KEY,
    plan_name TEXT NOT NULL UNIQUE,
    line TEXT NOT NULL,
    monthly_price_inr INTEGER NOT NULL,
    data_cap_gb INTEGER NOT NULL
);

-- Thirty agents. A30 handled no ticket; the row is kept so q04 can find it.
-- Loaded before tickets because tickets.agent_id references this key.
CREATE TABLE agents (
    agent_id TEXT NOT NULL PRIMARY KEY,
    agent_name TEXT NOT NULL,
    city TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after REAL NOT NULL
);

-- One row per subscriber who survived Part A.
-- autopay is an integer flag (1 = Yes, 0 = No), not the source text.
-- country is new: the clean file has no such column, and the default fills it.
-- support_calls_30d defaults to 0 so an insert that omits it still satisfies NOT NULL.
-- phone is UNIQUE: two accounts must not share a 10-digit number.
CREATE TABLE subscribers (
    subscriber_id TEXT NOT NULL PRIMARY KEY,
    name TEXT NOT NULL,
    phone TEXT NOT NULL UNIQUE,
    city TEXT NOT NULL,
    plan_id TEXT NOT NULL REFERENCES plans (plan_id),
    contract TEXT NOT NULL,
    tenure_months INTEGER NOT NULL,
    monthly_charges_inr REAL NOT NULL,
    support_calls_30d INTEGER NOT NULL DEFAULT 0,
    autopay INTEGER NOT NULL,
    signup_date TEXT,
    cancellation_reason TEXT,
    retention_offer_declined INTEGER NOT NULL,
    churned INTEGER NOT NULL,
    country TEXT NOT NULL DEFAULT 'India'
);

-- One row per ticket whose subscriber survived cleaning.
-- subscriber_id and agent_id are both foreign keys, so an orphan ticket or an
-- unknown agent is rejected. resolution_hours is NULL while the ticket is open.
CREATE TABLE tickets (
    ticket_id TEXT NOT NULL PRIMARY KEY,
    subscriber_id TEXT NOT NULL REFERENCES subscribers (subscriber_id),
    created_at TEXT NOT NULL,
    category TEXT NOT NULL,
    channel TEXT NOT NULL,
    priority TEXT NOT NULL,
    city TEXT NOT NULL,
    agent_id TEXT NOT NULL REFERENCES agents (agent_id),
    resolution_hours REAL,
    text TEXT NOT NULL
);

-- Six months of usage (2026-05 through 2026-10) for each remaining subscriber.
-- The natural key is the pair (subscriber_id, month): one reading per month.
-- subscriber_id points at subscribers, so a usage row cannot outlive its account.
CREATE TABLE monthly_usage (
    subscriber_id TEXT NOT NULL,
    month TEXT NOT NULL,
    data_gb REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month),
    FOREIGN KEY (subscriber_id) REFERENCES subscribers (subscriber_id)
);
