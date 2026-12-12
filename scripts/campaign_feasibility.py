"""Reproduce candidate campaign cutoff counts and the catalog-only exposure audit."""
import duckdb

from scripts.phase6_audit import CAMPAIGN, CATALOG, DAY_US, PROMOTION, SHOPPING, SOURCE, eligibility_query

CANDIDATES = ("2021-11-15", "2021-12-22", "2022-02-14", "2022-03-14", "2022-06-13")


def candidate_counts(db, cutoff):
    return db.execute(f"""
        WITH prior AS (
            SELECT customer_id, max(ts) AS last_shop
            FROM events WHERE ts < ? AND event_name IN {SHOPPING} GROUP BY customer_id
        ), mailed AS (
            SELECT DISTINCT customer_id FROM events WHERE ts = ? AND {CATALOG}
        )
        SELECT days, count(*), count(mailed.customer_id), count(*)-count(mailed.customer_id)
        FROM prior LEFT JOIN mailed USING (customer_id)
        CROSS JOIN (VALUES (14),(30),(60),(90)) thresholds(days)
        WHERE epoch_us(?::TIMESTAMPTZ) - epoch_us(last_shop) >= days * {DAY_US}::BIGINT
        GROUP BY days ORDER BY days
    """, [cutoff]*3).fetchall()


def marketing_counts(db, expected_customers=608_162):
    db.execute(f"CREATE TEMP TABLE eligible AS {eligibility_query()}")
    assert db.execute("SELECT count(*) FROM eligible").fetchone()[0] == expected_customers
    return db.execute(f"""
        WITH first_events AS (
            SELECT e.customer_id, min(ts) FILTER (WHERE {CATALOG}) AS catalog,
                min(ts) FILTER (WHERE {PROMOTION}) AS promotion
            FROM events e SEMI JOIN eligible USING(customer_id)
            WHERE ts > {CAMPAIGN} AND ts <= {CAMPAIGN}+INTERVAL '60 days'
                AND (({CATALOG}) OR ({PROMOTION}))
            GROUP BY e.customer_id
        ), flags AS (
            SELECT days, treated, coalesce(catalog <= {CAMPAIGN}+days*INTERVAL '1 day', false) AS c,
                coalesce(promotion <= {CAMPAIGN}+days*INTERVAL '1 day', false) AS p
            FROM eligible LEFT JOIN first_events USING(customer_id)
            CROSS JOIN (VALUES (7),(14),(21),(28),(30),(60)) windows(days)
        )
        SELECT days, treated, count(*), count(*) FILTER (WHERE c), count(*) FILTER (WHERE p),
            count(*) FILTER (WHERE c AND p), count(*) FILTER (WHERE NOT c AND NOT p)
        FROM flags GROUP BY days, treated ORDER BY days, treated DESC
    """).fetchall()


def main():
    with duckdb.connect() as db:
        db.execute("SET TimeZone='UTC'; SET threads=2; SET memory_limit='4 GB'")
        db.read_parquet(str(SOURCE)).create_view("source_events")
        db.execute("""CREATE VIEW events AS
            SELECT customer_id,event_name,ed_id,event_timestamp::TIMESTAMPTZ AS ts FROM source_events
        """)
        print("Candidate counts: cutoff, total, mailed, nonmailed")
        for day in CANDIDATES:
            counts = candidate_counts(db, f"{day} 00:00:00+00")
            if day == "2022-02-14":
                assert counts[2] == (60,608162,172101,436061)
            print(day, counts)
        print("Later marketing: days, original mailing, customers, catalog, promotion, both, neither")
        for row in marketing_counts(db):
            print(row)


if __name__ == "__main__":
    main()
