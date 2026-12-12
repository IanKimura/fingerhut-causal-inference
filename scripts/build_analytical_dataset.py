"""Build and validate the approved Phase 6 customer Parquet with blinded output."""
import argparse
import csv
from math import isclose
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb

from scripts.phase6_audit import CAMPAIGN, DAY_US, FOLLOWUP_END, HISTORY_START, SHOPPING, SOURCE, eligibility_query
from scripts.phase6_diagnostics import EXPECTED, distribution_query

DESTINATION = Path("data/processed/analytical_dataset.parquet")
SCHEMA = [
    ("customer_id", "VARCHAR"), ("treatment", "TINYINT"), ("outcome", "TINYINT"),
    ("shopping_recency", "DOUBLE"), ("shopping_frequency", "BIGINT"),
    ("purchase_count", "BIGINT"), ("catalog_count", "BIGINT"),
    ("promotion_count", "BIGINT"), ("observed_tenure", "DOUBLE"),
]
DISTRIBUTION_COLUMNS = {
    "Shopping recency (days)": "shopping_recency",
    "Shopping frequency (days)": "shopping_frequency",
    "Previous purchase events": "purchase_count",
    "Historical catalog events": "catalog_count",
    "Historical promotion events": "promotion_count",
    "Observed tenure (days)": "observed_tenure",
}


def construction_query():
    return f"""
        WITH reactivated AS (
            SELECT DISTINCT customer_id FROM events
            SEMI JOIN eligible USING (customer_id)
            WHERE ts > {CAMPAIGN} AND ts <= {FOLLOWUP_END} AND event_name IN {SHOPPING}
        )
        SELECT eligible.customer_id, treated::TINYINT AS treatment,
            (reactivated.customer_id IS NOT NULL)::TINYINT AS outcome,
            recency_us / {DAY_US} AS shopping_recency, shopping_days AS shopping_frequency,
            purchases AS purchase_count, catalogs AS catalog_count,
            promotions AS promotion_count, tenure_us / {DAY_US} AS observed_tenure
        FROM eligible LEFT JOIN reactivated USING (customer_id)
    """


def validate(db):
    schema = [(row[0], row[1]) for row in db.execute("DESCRIBE built").fetchall()]
    assert schema == SCHEMA, schema
    actual = dict(db.execute("SELECT treatment, count(*) FROM built GROUP BY treatment").fetchall())
    assert actual == EXPECTED, actual
    count, unique, bad_ids, invalid_outcome, invalid_covariates = db.execute(f"""
        SELECT count(*), count(DISTINCT customer_id),
            count(*) FILTER (WHERE customer_id IS NULL OR trim(customer_id) = ''),
            count(*) FILTER (WHERE outcome IS NULL OR outcome NOT IN (0, 1)),
            count(*) FILTER (WHERE shopping_recency IS NULL OR shopping_frequency IS NULL
                OR purchase_count IS NULL OR catalog_count IS NULL OR promotion_count IS NULL
                OR observed_tenure IS NULL OR NOT isfinite(shopping_recency)
                OR NOT isfinite(observed_tenure) OR shopping_recency < 60
                OR observed_tenure < shopping_recency OR shopping_frequency < 0
                OR shopping_frequency > date_diff('day', {HISTORY_START}, {CAMPAIGN})
                OR purchase_count < 0 OR catalog_count < 0 OR promotion_count < 0)
        FROM built
    """).fetchone()
    assert count == unique == sum(EXPECTED.values()) and bad_ids == 0
    assert invalid_outcome == 0, "Outcome domain validation failed"
    assert invalid_covariates == 0, "Covariate validation failed"
    mismatches = db.execute(f"""
        SELECT count(*) FROM built b FULL JOIN eligible e USING (customer_id)
        WHERE b.customer_id IS NULL OR e.customer_id IS NULL
           OR b.treatment IS DISTINCT FROM e.treated::TINYINT
           OR b.shopping_recency IS DISTINCT FROM e.recency_us / {DAY_US}
           OR b.shopping_frequency IS DISTINCT FROM e.shopping_days
           OR b.purchase_count IS DISTINCT FROM e.purchases
           OR b.catalog_count IS DISTINCT FROM e.catalogs
           OR b.promotion_count IS DISTINCT FROM e.promotions
           OR b.observed_tenure IS DISTINCT FROM e.tenure_us / {DAY_US}
    """).fetchone()[0]
    assert mismatches == 0
    checks = db.execute("""
        SELECT treatment, count(*) FILTER (WHERE observed_tenure < 365),
            count(*) FILTER (WHERE shopping_frequency = 0), sum(purchase_count),
            sum(catalog_count), sum(promotion_count)
        FROM built GROUP BY treatment ORDER BY treatment DESC
    """).fetchall()
    # Short tenure and zero shopping from E-009. Raw event totals from E-010.
    assert checks == [(1,172057,6,978,406793,1071991), (0,349552,43063,189928,561694,2063702)]


def reconcile_distributions(db, baseline):
    with baseline.open(newline="") as file:
        expected = {
            (row["covariate"], row["treated"] == "True"): row
            for row in csv.DictReader(file)
        }
    assert len(expected) == 12
    metrics = ("customers", "mean", "sample_sd", "min", "p01", "p25", "median", "p75", "p99", "max", "zeros")
    for name, column in DISTRIBUTION_COLUMNS.items():
        # Use the E-010 summarizer with the reopened Parquet as its input.
        for treated, *actual in db.execute(distribution_query(column)).fetchall():
            baseline_row = expected[name, treated]
            for metric, observed in zip(metrics, actual, strict=True):
                assert isclose(observed, float(baseline_row[metric]), rel_tol=1e-10, abs_tol=1e-10), (
                    name, treated, metric
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e010-distributions", type=Path, help="Optional aggregate distributions.csv from E-010")
    args = parser.parse_args()
    start = perf_counter()
    before = SOURCE.stat()
    if os.path.lexists(DESTINATION):
        raise FileExistsError(DESTINATION)
    with TemporaryDirectory(prefix=".analytical-build-", dir=DESTINATION.parent) as scratch, duckdb.connect() as db:
        db.execute("SET TimeZone = 'UTC'; SET threads = 2; SET memory_limit = '4 GB'")
        db.execute("SET temp_directory = ?", [str(Path(scratch) / "spill")])
        db.read_parquet(str(SOURCE)).create_view("source_events")
        db.execute("""CREATE VIEW events AS
            SELECT customer_id, event_name, ed_id, event_timestamp::TIMESTAMPTZ AS ts FROM source_events
        """)
        db.execute(f"CREATE TEMP TABLE eligible AS {eligibility_query()}")
        staged = Path(scratch) / DESTINATION.name
        db.execute(f"COPY ({construction_query()} ORDER BY customer_id) TO ? (FORMAT PARQUET, COMPRESSION SNAPPY)", [str(staged)])
        db.read_parquet(str(staged)).create_view("built")
        validate(db)
        if args.e010_distributions is not None:
            db.execute("DROP TABLE eligible")
            db.execute("CREATE TEMP VIEW eligible AS SELECT *, treatment=1 AS treated FROM built")
            reconcile_distributions(db, args.e010_distributions)
            print("E-010 distribution reconciliation passed (12 group/covariate summaries)")
        after = SOURCE.stat()
        assert (before.st_ino, before.st_size, before.st_mtime_ns) == (
            after.st_ino, after.st_size, after.st_mtime_ns
        )
        # Publish the validated file atomically without replacing an existing path.
        os.link(staged, DESTINATION)
    print(f"Validated {sum(EXPECTED.values()):,} rows and {len(SCHEMA)} columns")
    print("Population, schema, blinded outcome domain, and covariate validation passed")
    print("Source metadata unchanged")
    print(f"Output bytes {DESTINATION.stat().st_size:,}")
    print(f"Elapsed seconds {perf_counter() - start:.2f}")
    print(f"Peak RSS MiB {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f}")


if __name__ == "__main__":
    main()
