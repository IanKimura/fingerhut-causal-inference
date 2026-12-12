"""Read-only Phase 6 audit. Run from the repository root."""
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb

SOURCE = Path("data/processed/export.parquet")
CAMPAIGN = "TIMESTAMPTZ '2022-02-14 00:00:00+00'"
HISTORY_START = "TIMESTAMPTZ '2021-02-14 00:00:00+00'"
FOLLOWUP_END = "TIMESTAMPTZ '2022-02-28 00:00:00+00'"
SHOPPING = (
    "browse_products", "view_cart", "add_to_cart", "begin_checkout",
    "place_order_web", "place_order_phone",
)
PURCHASE = ("place_order_web", "place_order_phone")
CATALOG = "event_name = 'catalog_(mail)' AND ed_id = '21'"
PROMOTION = "event_name = 'promotion_created'"
ROW_COLUMNS = (
    "customer_id", "account_id", "ed_id", "event_name", "event_timestamp",
    "journey_steps_until_end",
)
DAY_US = 86_400_000_000


def eligibility_query():
    # Only strictly earlier rows feed the six history measures.
    return f"""
        WITH prior AS (
            SELECT customer_id,
                min(ts) AS first_event,
                max(ts) FILTER (WHERE event_name IN {SHOPPING}) AS last_shopping,
                count(DISTINCT ts::DATE) FILTER (
                    WHERE ts >= {HISTORY_START} AND event_name IN {SHOPPING}
                ) AS shopping_days,
                count(*) FILTER (
                    WHERE ts >= {HISTORY_START} AND event_name IN {PURCHASE}
                ) AS purchases,
                count(*) FILTER (WHERE ts >= {HISTORY_START} AND {CATALOG}) AS catalogs,
                count(*) FILTER (WHERE ts >= {HISTORY_START} AND {PROMOTION}) AS promotions
            FROM events
            WHERE ts < {CAMPAIGN}
            GROUP BY customer_id
        ), mailed AS (
            SELECT DISTINCT customer_id FROM events WHERE ts = {CAMPAIGN} AND {CATALOG}
        )
        SELECT prior.customer_id, mailed.customer_id IS NOT NULL AS treated,
            epoch_us({CAMPAIGN}) - epoch_us(last_shopping) AS recency_us,
            shopping_days, purchases, catalogs, promotions,
            epoch_us({CAMPAIGN}) - epoch_us(first_event) AS tenure_us
        FROM prior LEFT JOIN mailed USING (customer_id)
        WHERE last_shopping <= {CAMPAIGN} - INTERVAL '60 days'
    """


def duplicate_query(keys, *, by_event=False):
    columns = ", ".join(keys)
    label = "event_name, " if by_event else ""
    group = "GROUP BY event_name ORDER BY event_name" if by_event else ""
    return f"""
        WITH multiplicity AS (
            SELECT {columns}, count(*) AS n FROM events GROUP BY {columns}
        )
        SELECT {label}sum(n) AS records,
               count(*) FILTER (WHERE n > 1) AS repeated_keys,
               coalesce(sum(n - 1), 0) AS excess_rows,
               coalesce(sum(n) FILTER (WHERE n > 1), 0) AS rows_in_repeated_keys
        FROM multiplicity {group}
    """


def run_audit(db, source):
    def report(label, sql):
        start = perf_counter()
        rows = db.execute(sql).fetchall()
        print(label, rows, "seconds", round(perf_counter() - start, 2), flush=True)
        return rows

    db.read_parquet(str(source)).create_view("source_events")
    db.execute("""
        CREATE VIEW events AS
        SELECT *, try_cast(event_timestamp AS TIMESTAMPTZ) AS ts FROM source_events
    """)
    total = report("coverage", f"""
        SELECT count(*), min(ts)::VARCHAR, max(ts)::VARCHAR,
            count(*) FILTER (WHERE ts >= {HISTORY_START} AND ts < {CAMPAIGN}),
            count(DISTINCT ts::DATE) FILTER (WHERE ts >= {HISTORY_START} AND ts < {CAMPAIGN}),
            count(*) FILTER (WHERE ts > {CAMPAIGN} AND ts <= {FOLLOWUP_END}),
            count(DISTINCT ts::DATE) FILTER (WHERE ts > {CAMPAIGN} AND ts <= {FOLLOWUP_END})
        FROM events
    """)[0][0]
    daily = report("daily coverage", """
        WITH counts AS (SELECT ts::DATE AS date_utc, count(*) AS n FROM events GROUP BY 1)
        SELECT count(*), max(date_utc)-min(date_utc)+1-count(*) AS missing_dates, sum(n)
        FROM counts
    """)[0]
    assert daily[2] == total
    monthly = report("monthly events", """
        SELECT date_trunc('month', ts)::DATE::VARCHAR, count(*) FROM events GROUP BY 1 ORDER BY 1
    """)
    assert sum(n for _, n in monthly) == total
    report("historical daily volume", f"""
        WITH counts AS (
            SELECT ts::DATE AS date_utc, count(*) AS n FROM events
            WHERE ts >= {HISTORY_START} AND ts < {CAMPAIGN} GROUP BY 1
        )
        SELECT min(n), median(n), max(n), arg_min(date_utc, n ORDER BY date_utc)::VARCHAR,
            arg_max(date_utc, n ORDER BY date_utc)::VARCHAR FROM counts
    """)
    checks = []
    for col in ("customer_id", "event_timestamp", "event_name", "ed_id"):
        checks.extend(
            f"count(*) FILTER (WHERE {condition})" for condition in (
                f"{col} IS NULL", f"{col} = ''",
                f"regexp_full_match({col}, '[[:space:]]+')",
                f"{col} IN ('NULL', 'NA')",
            )
        )
    report("missing (null, empty, whitespace-only, literal NULL/NA per field)", f"""
        SELECT {", ".join(checks)},
            count(*) FILTER (WHERE event_timestamp IS NOT NULL AND ts IS NULL),
            count(*) FILTER (WHERE ts IS NOT NULL AND NOT isfinite(ts))
        FROM events
    """)
    required = (*SHOPPING, "catalog_(mail)", "promotion_created")
    labels = report("event types (all records/customers, historical records/customers)", f"""
        SELECT event_name, ed_id, count(*), count(DISTINCT customer_id),
            count(*) FILTER (WHERE ts >= {HISTORY_START} AND ts < {CAMPAIGN}),
            count(DISTINCT customer_id) FILTER (WHERE ts >= {HISTORY_START} AND ts < {CAMPAIGN})
        FROM events WHERE event_name IN {required} OR ed_id = '21'
        GROUP BY event_name, ed_id ORDER BY event_name, ed_id
    """)
    assert {r[0] for r in labels} == set(required)
    assert [(name, code) for name, code, *_ in labels if name == "catalog_(mail)" or code == "21"] == [
        ("catalog_(mail)", "21")
    ]
    exact = report("identical rows across six stored fields", duplicate_query(ROW_COLUMNS))[0]
    assert exact[0] == total and exact[2] + exact[1] == exact[3]
    duplicates = report(
        "customer / UTC timestamp / event label repeats",
        duplicate_query(("customer_id", "ts", "event_name"), by_event=True),
    )
    assert sum(row[1] for row in duplicates) == total
    assert all(row[2] + row[3] == row[4] for row in duplicates)
    print("repeat totals", tuple(sum(row[i] for row in duplicates) for i in (1, 2, 3, 4)))
    pop = report("eligible group, customers, unique, short tenure, zero shopping, null measures, ranges", f"""
        WITH eligible AS ({eligibility_query()})
        SELECT CASE WHEN grouping(treated) = 1 THEN 'overall'
                    WHEN treated THEN 'treated' ELSE 'untreated' END,
            count(*), count(DISTINCT customer_id),
            count(*) FILTER (WHERE tenure_us < 365 * {DAY_US}::BIGINT),
            count(*) FILTER (WHERE shopping_days = 0),
            count(*) FILTER (WHERE recency_us IS NULL OR tenure_us IS NULL OR shopping_days IS NULL
                OR purchases IS NULL OR catalogs IS NULL OR promotions IS NULL),
            min(recency_us)/{DAY_US}, max(recency_us)/{DAY_US},
            min(shopping_days), max(shopping_days), min(purchases), max(purchases),
            min(catalogs), max(catalogs), min(promotions), max(promotions),
            min(tenure_us)/{DAY_US}, max(tenure_us)/{DAY_US}
        FROM eligible GROUP BY GROUPING SETS ((treated), ()) ORDER BY 1
    """)
    assert [(r[0], r[1]) for r in pop] == [
        ("overall", 608162), ("treated", 172101), ("untreated", 436061)
    ]
    assert all(r[1] == r[2] and r[5] == 0 and r[6] >= 60 for r in pop)
    assert all(pop[0][i] == pop[1][i] + pop[2][i] for i in (1, 3, 4))


def main():
    start = perf_counter()
    before = SOURCE.stat()
    with TemporaryDirectory(prefix="fingerhut-phase6-") as scratch, duckdb.connect() as db:
        db.execute("SET TimeZone = 'UTC'; SET threads = 2; SET memory_limit = '4 GB'")
        db.execute("SET temp_directory = ?", [scratch])
        run_audit(db, SOURCE)
    after = SOURCE.stat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns) == (
        after.st_ino, after.st_size, after.st_mtime_ns
    )
    print("elapsed seconds", round(perf_counter() - start, 2))
    print("peak process resident memory (MiB)", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1))


if __name__ == "__main__":
    main()
