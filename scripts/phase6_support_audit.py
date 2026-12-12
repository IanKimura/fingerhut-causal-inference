"""E-014 assignment and untreated support audit. Outputs aggregates only."""
import resource
from time import perf_counter

import duckdb

from scripts.build_analytical_dataset import DESTINATION
from scripts.phase6_audit import CAMPAIGN, CATALOG, HISTORY_START, PROMOTION, SOURCE
from scripts.phase6_propensity import COVARIATES, EXPECTED

# These are descriptive grids, not inclusion rules.
COARSE_COUNTS = {
    "shopping_frequency": (0, 1, 3, 7),
    "purchase_count": (0, 1),
    "catalog_count": (0, 1, 3, 7),
    "promotion_count": (0, 1, 3, 7),
}


def grouped_count(column, cuts):
    return "CASE " + " ".join(
        f"WHEN {column} <= {cut} THEN {i}" for i, cut in enumerate(cuts)
    ) + f" ELSE {len(cuts)} END"


def run(db):
    def report(label, sql):
        rows = db.execute(sql).fetchall()
        print(label, rows, flush=True)
        return rows

    db.read_parquet(str(SOURCE)).create_view("source_events")
    db.read_parquet(str(DESTINATION)).create_view("analytical")
    print("source fields", db.execute("DESCRIBE source_events").fetchall())
    db.execute(f"CREATE TEMP TABLE pop AS SELECT customer_id, treatment, {', '.join(COVARIATES)} FROM analytical")
    counts = report("population", "SELECT treatment,count(*),count(DISTINCT customer_id) FROM pop GROUP BY 1 ORDER BY 1")
    assert {t: n for t,n,u in counts if n == u} == EXPECTED
    db.execute("""
        CREATE VIEW events AS SELECT customer_id, account_id, event_name, ed_id,
            event_timestamp::TIMESTAMPTZ AS ts FROM source_events
    """)
    db.execute(f"""
        CREATE TEMP TABLE campaign AS SELECT DISTINCT customer_id FROM events
        WHERE ts = {CAMPAIGN} AND {CATALOG}
    """)
    db.execute(f"""
        CREATE TEMP TABLE promotion_history AS
        SELECT customer_id,
            count(*) FILTER (WHERE ts >= {HISTORY_START} AND ts < {CAMPAIGN}) AS historical,
            count(*) FILTER (WHERE ts < {HISTORY_START}) AS earlier,
            count(*) FILTER (WHERE ts = {CAMPAIGN}) AS tied,
            max(ts) FILTER (WHERE ts >= {HISTORY_START} AND ts < {CAMPAIGN}) AS latest_historical
        FROM events WHERE ts <= {CAMPAIGN} AND {PROMOTION} GROUP BY customer_id
    """)
    reconciliation = report("reconciliation", """
        SELECT count(*) FILTER (WHERE p.treatment <> CAST(c.customer_id IS NOT NULL AS INTEGER)),
               count(*) FILTER (WHERE p.promotion_count <> coalesce(h.historical,0))
        FROM pop p LEFT JOIN campaign c USING(customer_id)
        LEFT JOIN promotion_history h USING(customer_id)
    """)
    assert reconciliation == [(0,0)]
    report("promotion timing by group", """
        SELECT treatment, count(*) FILTER (WHERE promotion_count=0),
            count(*) FILTER (WHERE promotion_count=0 AND earlier>0),
            count(*) FILTER (WHERE promotion_count=0 AND coalesce(earlier,0)=0),
            count(*) FILTER (WHERE tied>0), min(latest_historical)::VARCHAR,
            max(latest_historical)::VARCHAR
        FROM pop LEFT JOIN promotion_history USING(customer_id) GROUP BY 1 ORDER BY 1 DESC
    """)
    report("campaign broader comparison", """
        SELECT count(*), count(*) FILTER (WHERE p.customer_id IS NOT NULL),
            count(*) FILTER (WHERE coalesce(historical,0)=0),
            count(*) FILTER (WHERE coalesce(historical,0)=0 AND p.customer_id IS NULL),
            count(*) FILTER (WHERE coalesce(historical,0)=0 AND coalesce(earlier,0)=0)
        FROM campaign c LEFT JOIN pop p USING(customer_id) LEFT JOIN promotion_history h USING(customer_id)
    """)
    report("promotion counts by group", """
        SELECT promotion_count,count(*) FILTER(WHERE treatment=1),count(*) FILTER(WHERE treatment=0)
        FROM pop GROUP BY 1 ORDER BY 1
    """)
    report("last historical promotion age in days", f"""
        SELECT treatment,count(latest_historical),
            quantile_cont(epoch({CAMPAIGN}-latest_historical)/86400,[.01,.25,.5,.75,.99])
        FROM pop LEFT JOIN promotion_history USING(customer_id) GROUP BY 1 ORDER BY 1 DESC
    """)
    report("top latest historical promotion dates by arm", """
        WITH tally AS (
            SELECT treatment, latest_historical::DATE AS promo_date, count(*) AS customers
            FROM pop JOIN promotion_history USING(customer_id)
            WHERE latest_historical IS NOT NULL GROUP BY 1,2
        )
        SELECT treatment,promo_date::VARCHAR,customers FROM tally
        QUALIFY row_number() OVER (PARTITION BY treatment ORDER BY customers DESC,promo_date)<=5
        ORDER BY treatment DESC,customers DESC,promo_date
    """)
    report("February 11 promotion by arm", """
        WITH feb11 AS (
            SELECT DISTINCT customer_id FROM events
            WHERE event_name='promotion_created'
              AND ts>=TIMESTAMPTZ '2022-02-11 00:00:00+00'
              AND ts<TIMESTAMPTZ '2022-02-12 00:00:00+00'
        )
        SELECT treatment,count(*) FILTER(WHERE feb11.customer_id IS NOT NULL),
            count(*) FILTER(WHERE feb11.customer_id IS NULL)
        FROM pop LEFT JOIN feb11 USING(customer_id) GROUP BY 1 ORDER BY 1 DESC
    """)
    profiles = {
        "exact": ", ".join(COVARIATES),
        "fine": "floor(shopping_recency/15), floor(observed_tenure/30), shopping_frequency, purchase_count, catalog_count, promotion_count",
        "coarse": ", ".join(["floor(shopping_recency/30)", "floor(observed_tenure/60)"] +
                           [grouped_count(c, cuts) for c,cuts in COARSE_COUNTS.items()]),
    }
    for name, keys in profiles.items():
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE support AS
            SELECT *, count(*) FILTER (WHERE treatment=0) OVER (PARTITION BY {keys}) AS controls
            FROM pop
        """)
        result = report(name + " support", """
            SELECT count(*),count(*) FILTER (WHERE controls=0),
                count(*) FILTER (WHERE controls BETWEEN 1 AND 4),
                count(*) FILTER (WHERE controls>=5),quantile_disc(controls,[.1,.5,.9])
            FROM support WHERE treatment=1
        """)[0]
        assert result[0] == EXPECTED[True] == sum(result[1:4])
        if name != "exact":
            report(name + " subgroups", """
                SELECT label,count(*),count(*) FILTER (WHERE controls=0),
                    count(*) FILTER (WHERE controls BETWEEN 1 AND 4)
                FROM (SELECT *, unnest(list_filter([
                    CASE WHEN observed_tenure<90 THEN 'tenure <90d' END,
                    CASE WHEN observed_tenure>=365 THEN 'tenure >=365d' END,
                    CASE WHEN shopping_recency<90 THEN 'recency <90d' END,
                    CASE WHEN shopping_frequency=0 THEN 'zero shopping days' END,
                    CASE WHEN purchase_count>0 THEN 'any purchase' END,
                    CASE WHEN catalog_count>=8 THEN 'catalog >=8' END,
                    CASE WHEN promotion_count>=8 THEN 'promotion >=8' END,
                    CASE WHEN promotion_count>=16 THEN 'promotion >=16' END
                ], lambda x: x IS NOT NULL)) AS label FROM support WHERE treatment=1)
                GROUP BY label ORDER BY label
            """)
    db.execute(f"""
        CREATE TEMP TABLE eligible_accounts AS
        SELECT DISTINCT e.customer_id, e.account_id, p.treatment
        FROM events e JOIN pop p USING(customer_id) WHERE ts < {CAMPAIGN}
    """)
    report("account multiplicity within eligible population", """
        WITH ca AS (SELECT customer_id,count(*) AS accounts FROM eligible_accounts GROUP BY 1)
        SELECT count(*),count(*) FILTER(WHERE accounts>1),max(accounts) FROM ca
    """)
    db.execute("""
        CREATE TEMP TABLE shared AS SELECT account_id,count(*) AS n,
            min(treatment) <> max(treatment) AS mixed
        FROM eligible_accounts GROUP BY 1 HAVING count(*)>1
    """)
    report("shared account keys", "SELECT count(*),count(*) FILTER(WHERE mixed),max(n) FROM shared")
    report("eligible customers linked to shared keys", """
        SELECT count(DISTINCT e.customer_id),
            count(DISTINCT e.customer_id) FILTER(WHERE e.treatment=1),
            count(DISTINCT e.customer_id) FILTER(WHERE e.treatment=0),
            count(DISTINCT e.customer_id) FILTER(WHERE s.mixed)
        FROM eligible_accounts e JOIN shared s USING(account_id)
    """)


def main():
    start = perf_counter()
    inputs = (SOURCE, DESTINATION)
    before = [(s.st_ino,s.st_size,s.st_mtime_ns) for s in map(lambda p: p.stat(), inputs)]
    with duckdb.connect() as db:
        db.execute("SET TimeZone='UTC'; SET threads=2; SET memory_limit='4 GB'")
        run(db)
    assert [(s.st_ino,s.st_size,s.st_mtime_ns) for s in map(lambda p: p.stat(), inputs)] == before
    print("elapsed seconds", round(perf_counter()-start, 2), "peak RSS MiB",
          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1))


if __name__ == "__main__":
    main()
