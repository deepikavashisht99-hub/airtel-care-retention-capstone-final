-- Part B query catalogue.
-- run_queries.py splits this file on lines that are exactly "-- name: <identifier>".
-- No other line may use that form. Each block below is one SQLite statement.
-- Every ORDER BY is there so a re-run cannot shuffle the rows: Part D later
-- splits q09 in file order, and a different order would move that split.

-- name: q01_filter
-- Subscribers in Delhi or Pune, paying 600 to 900 inclusive, whose name starts
-- with A. Highest charge first; subscriber_id breaks ties (ascending, so S0995
-- precedes S1238 at the same charge). LIMIT/OFFSET keeps rows 6 through 15 of
-- that ordering. The same filter without those two clauses returns 31 rows.
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
-- One row per plan that actually has subscribers (INNER JOIN drops retired P08).
-- churn_rate_pct is a percentage. 100.0 forces real division: SQLite divides
-- two integers as integers, and 100 * 35 / 539 would be 6 instead of 6.49.
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
-- Same plans, but the retired plan stays in the result.
-- COUNT(s.subscriber_id) ignores the NULL-extended row, so P08 is 0.
-- COUNT(*) would count that manufactured row and report 1 for P08.
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
-- Agents with no matching ticket. The IS NULL test keeps only the unmatched
-- side of the left join, which is agent A30 (Anita Gupta) on this data.
SELECT
    a.agent_id,
    a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t ON t.agent_id = a.agent_id
WHERE t.agent_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
-- One row, four counts of DISTINCT subscriber_id.
-- Each side is DISTINCT before the set operator, so a person with several
-- billing tickets is counted once per side. UNION ALL then keeps a person who
-- raised both categories twice (1501 = 1261 + 240). UNION counts them once,
-- INTERSECT counts only the overlap, EXCEPT counts billing without router.
SELECT
    (
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE category = 'billing'
            UNION ALL
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE category = 'router'
        ) AS billing_or_router_all
    ) AS n_union_all,
    (
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE category = 'billing'
            UNION
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE category = 'router'
        ) AS billing_or_router
    ) AS n_union,
    (
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE category = 'billing'
            INTERSECT
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE category = 'router'
        ) AS both_categories
    ) AS n_intersect,
    (
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE category = 'billing'
            EXCEPT
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE category = 'router'
        ) AS billing_without_router
    ) AS n_billing_only;

-- name: q06_slow_billing_subscribers
-- Two chained CTEs: closed billing tickets, then one average per subscriber.
-- The scalar subquery is the overall average of those same closed tickets
-- (ticket-level, not the average of the subscriber averages). "Above" is a
-- strict greater-than. Highest average first, subscriber_id breaks ties.
WITH closed_billing AS (
    SELECT
        subscriber_id,
        resolution_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
),
per_subscriber AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM closed_billing
    GROUP BY subscriber_id
)
SELECT
    subscriber_id,
    n_tickets,
    avg_hours
FROM per_subscriber
WHERE avg_hours > (SELECT AVG(resolution_hours) FROM closed_billing)
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
-- Top 3 subscribers by charge in each city.
-- row_num breaks charge ties by subscriber_id, so it is a unique position.
-- rnk and dense_rnk do not: they order by charge only, so two people on the
-- same charge share a rank. That is why Jaipur's third row is row_num 3,
-- rnk 3, dense_rnk 2 (two subscribers tied above S0342).
-- The city average is computed before the top-3 filter, over every subscriber
-- in the city, then rounded to 2 decimals.
WITH ranked AS (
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
        ROUND(
            AVG(monthly_charges_inr) OVER (PARTITION BY city),
            2
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC;

-- name: q08_usage_trend
-- October usage against September (LAG) and a 3-month moving average that
-- ends in October (August, September, October). The window is computed on
-- every month first; filtering to 2026-10 in the same SELECT would run before
-- the window and would leave LAG with nothing to look at.
-- usage_change_pct and usage_3m_avg_gb are the two columns Part D splits on,
-- so they are rounded here. SQLite ROUND halves away from zero.
WITH windowed AS (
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
)
SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    prev_gb AS usage_sep_gb,
    ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
    ROUND(avg_3m, 2) AS usage_3m_avg_gb
FROM windowed
WHERE month = '2026-10'
ORDER BY subscriber_id ASC;

-- name: q09_features
-- One row per subscriber, the feature table Part D trains on.
-- Three CTEs: all tickets (count plus average over closed tickets), high
-- priority tickets only, and the October slice of the q08 window.
-- plans is an INNER JOIN (line comes from the plan). The two ticket CTEs are
-- LEFT JOINs so a subscriber with no ticket of that kind stays in the result
-- with NULL. Those NULLs are intentional: Part D turns the two counts into 0,
-- and a COALESCE here would hide the "no ticket" rows the acceptance counts.
-- October usage is an INNER JOIN because every remaining subscriber has all
-- six months. avg_resolution_hours, usage_change_pct and usage_3m_avg_gb are
-- rounded to 2 decimals. Rows are ordered by subscriber_id.
WITH ticket_activity AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
october_usage AS (
    SELECT
        subscriber_id,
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
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    t.tickets_90d,
    t.avg_resolution_hours,
    h.high_priority_tickets,
    u.usage_change_pct,
    u.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers AS s
INNER JOIN plans AS p ON p.plan_id = s.plan_id
INNER JOIN october_usage AS u ON u.subscriber_id = s.subscriber_id
LEFT JOIN ticket_activity AS t ON t.subscriber_id = s.subscriber_id
LEFT JOIN high_priority AS h ON h.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id ASC;
