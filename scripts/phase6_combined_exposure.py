"""D-020 combined exposure feasibility audit. Report aggregates only."""
import resource
from time import perf_counter

import duckdb
import numpy as np

from scripts.build_analytical_dataset import DESTINATION
from scripts.phase6_audit import CAMPAIGN, CATALOG, DAY_US, HISTORY_START, PROMOTION, PURCHASE, SHOPPING, SOURCE
from scripts.phase6_propensity import COVARIATES, balance_row

BASELINE = "TIMESTAMPTZ '2022-02-11 00:00:00+00'"
PROMOTION_END = "TIMESTAMPTZ '2022-02-12 00:00:00+00'"
PROVISIONAL_HISTORY_START = "TIMESTAMPTZ '2021-02-11 00:00:00+00'"


def baseline_query(cutoff, history_start):
    return f"""
        WITH history AS (
            SELECT customer_id, min(ts) AS first_event,
                max(ts) FILTER (WHERE event_name IN {SHOPPING}) AS last_shop,
                count(DISTINCT ts::DATE) FILTER(
                    WHERE ts >= {history_start} AND event_name IN {SHOPPING}) AS shopping_frequency,
                count(*) FILTER(WHERE ts >= {history_start} AND event_name IN {PURCHASE}) AS purchase_count,
                count(*) FILTER(WHERE ts >= {history_start} AND {CATALOG}) AS catalog_count,
                count(*) FILTER(WHERE ts >= {history_start} AND {PROMOTION}) AS promotion_count
            FROM events WHERE ts < {cutoff} GROUP BY customer_id
        )
        SELECT customer_id, (epoch_us({cutoff})-epoch_us(last_shop))/{DAY_US} AS shopping_recency,
            shopping_frequency, purchase_count, catalog_count, promotion_count,
            (epoch_us({cutoff})-epoch_us(first_event))/{DAY_US} AS observed_tenure
        FROM history WHERE last_shop <= {cutoff} - INTERVAL '60 days'
    """


def exposure_query():
    return f"""
        SELECT customer_id,
            count(*) FILTER(WHERE ts >= {BASELINE} AND ts < {PROMOTION_END} AND {PROMOTION}) AS feb11_promos,
            count(*) FILTER(WHERE ts = {CAMPAIGN} AND {CATALOG}) AS feb14_catalogs
        FROM events
        WHERE (ts >= {BASELINE} AND ts < {PROMOTION_END} AND {PROMOTION})
           OR (ts = {CAMPAIGN} AND {CATALOG})
        GROUP BY customer_id
    """


def run(db):
    def report(label, sql):
        rows = db.execute(sql).fetchall()
        print(label, rows, flush=True)
        return rows

    db.read_parquet(str(SOURCE)).create_view("source_events")
    db.read_parquet(str(DESTINATION)).create_view("catalog_analytical")
    db.execute("""
        CREATE VIEW events AS SELECT customer_id,event_name,ed_id,
            event_timestamp::TIMESTAMPTZ AS ts FROM source_events
    """)
    db.execute("CREATE TEMP TABLE exposures AS " + exposure_query())
    report("event identifiers and exact timestamp range",
           f"""SELECT event_name,ed_id,count(*),count(DISTINCT customer_id),count(DISTINCT ts),
                    min(ts)::VARCHAR,max(ts)::VARCHAR
                FROM events WHERE (ts >= {BASELINE} AND ts < {PROMOTION_END} AND {PROMOTION})
                    OR (ts = {CAMPAIGN} AND {CATALOG}) GROUP BY 1,2 ORDER BY 1,2""")
    report("most frequent exact February 11 promotion times", f"""
        SELECT ts::VARCHAR,count(*) AS n FROM events
        WHERE ts >= {BASELINE} AND ts < {PROMOTION_END} AND {PROMOTION}
        GROUP BY ts ORDER BY n DESC,ts LIMIT 5
    """)
    report("intervening recorded catalog timestamps", f"""
        SELECT ts::VARCHAR,count(*) FROM events
        WHERE ts >= {BASELINE} AND ts < {CAMPAIGN} AND {CATALOG} GROUP BY ts ORDER BY ts
    """)
    db.execute("CREATE TEMP TABLE earlier AS " + baseline_query(BASELINE, PROVISIONAL_HISTORY_START))
    db.execute(f"CREATE TEMP TABLE old AS SELECT customer_id, treatment, {', '.join(COVARIATES)} FROM catalog_analytical")
    compare = " OR ".join(f"p.{c} IS DISTINCT FROM o.{c}" for c in COVARIATES)
    mismatch = report("old cutoff replay differences", f"""
        WITH replay AS ({baseline_query(CAMPAIGN, HISTORY_START)})
        SELECT count(*) FROM replay p FULL JOIN old o USING(customer_id)
        WHERE p.customer_id IS NULL OR o.customer_id IS NULL OR {compare}
    """)
    assert mismatch == [(0,)]
    db.execute("""
        CREATE TEMP TABLE counted AS SELECT b.*, coalesce(feb11_promos,0) AS feb11_promos,
            coalesce(feb14_catalogs,0) AS feb14_catalogs
        FROM earlier b LEFT JOIN exposures USING(customer_id)
    """)
    groups = report("provisional groups (promotion, catalog, customers, zero prior promo, multiple exposure records)", """
        SELECT feb11_promos>0,feb14_catalogs>0,count(*),
            count(*) FILTER(WHERE promotion_count=0),
            count(*) FILTER(WHERE feb11_promos>1),count(*) FILTER(WHERE feb14_catalogs>1)
        FROM counted GROUP BY 1,2 ORDER BY 1 DESC,2 DESC
    """)
    n, distinct_ids = db.execute("SELECT count(*),count(DISTINCT customer_id) FROM earlier").fetchone()
    assert len(groups) == 4 and sum(row[2] for row in groups) == n == distinct_ids
    transitions = report("eligibility by exposure group (in both baselines, only earlier, only old)", """
        WITH joined AS (
            SELECT coalesce(b.customer_id,o.customer_id) AS customer_id,
                b.customer_id IS NOT NULL AS earlier_eligible,o.customer_id IS NOT NULL AS old_eligible
            FROM earlier b FULL JOIN old o USING(customer_id)
        )
        SELECT coalesce(feb11_promos,0)>0,coalesce(feb14_catalogs,0)>0,
            count(*) FILTER(WHERE earlier_eligible AND old_eligible),
            count(*) FILTER(WHERE earlier_eligible AND NOT old_eligible),
            count(*) FILTER(WHERE old_eligible AND NOT earlier_eligible)
        FROM joined LEFT JOIN exposures USING(customer_id) GROUP BY 1,2 ORDER BY 1 DESC,2 DESC
    """)
    assert sum(r[2]+r[3] for r in transitions) == n
    assert sum(r[2]+r[4] for r in transitions) == 608162
    measures = ", ".join(f"count(*) FILTER(WHERE b.{c} IS DISTINCT FROM o.{c})" for c in COVARIATES)
    report("changed covariates at earlier baseline (overlap denominator, then approved order)", f"""
        SELECT count(*), {measures} FROM earlier b JOIN old o USING(customer_id)
    """)
    report("between-baseline records included in the old covariate history", f"""
        SELECT count(DISTINCT e.customer_id),
            count(DISTINCT e.customer_id) FILTER(WHERE event_name IN {SHOPPING}),
            count(DISTINCT e.customer_id) FILTER(WHERE event_name IN {PURCHASE}),
            count(DISTINCT e.customer_id) FILTER(WHERE {CATALOG}),
            count(DISTINCT e.customer_id) FILTER(WHERE {PROMOTION})
        FROM events e SEMI JOIN old USING(customer_id) WHERE ts >= {BASELINE} AND ts < {CAMPAIGN}
    """)
    group_means = ", ".join(f"avg({c})" for c in COVARIATES)
    report("four-group means (approved order)", f"""
        SELECT feb11_promos>0,feb14_catalogs>0,count(*),{group_means}
        FROM counted GROUP BY 1,2 ORDER BY 1 DESC,2 DESC
    """)
    data = db.execute(f"""
        SELECT feb11_promos>0 AS exposed,{', '.join(COVARIATES)}
        FROM counted WHERE (feb11_promos>0)=(feb14_catalogs>0)
    """).fetchnumpy()
    # Comparison only. All four groups remain in the audit population.
    assert not any(np.ma.is_masked(v) for v in data.values())
    for name in COVARIATES:
        print("both vs neither", balance_row(name, data[name].astype(float), data["exposed"],
                                              np.ones(len(data["exposed"])))[:-1])
    report("file-wide date bounds using timestamps only",
           "SELECT min(ts)::VARCHAR,max(ts)::VARCHAR FROM events")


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
