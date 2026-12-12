"""D-016A aggregate diagnostics. Run from the repo root with python -m."""
import argparse
import csv
from math import sqrt
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb

from scripts.phase6_audit import (
    CAMPAIGN, CATALOG, DAY_US, HISTORY_START, PROMOTION, PURCHASE, SOURCE,
    eligibility_query,
)

COVARIATES = {
    "Shopping recency (days)": f"recency_us / {DAY_US}",
    "Shopping frequency (days)": "shopping_days",
    "Previous purchase events": "purchases",
    "Historical catalog events": "catalogs",
    "Historical promotion events": "promotions",
    "Observed tenure (days)": f"tenure_us / {DAY_US}",
}
TENURE_LABELS = ("<90", "90–<180", "180–<270", "270–<365", "≥365")
EVENT_LABELS = (*PURCHASE, "catalog_(mail)", "promotion_created")
EXPECTED = {True: 172101, False: 436061}


def tenure_expression():
    branches = " ".join(
        f"WHEN tenure_us < {days * DAY_US} THEN {i}"
        for i, days in enumerate((90, 180, 270, 365))
    )
    return f"CASE {branches} ELSE 4 END"


def repeated_keys_query():
    return f"""
        SELECT e.customer_id, e.ts, e.event_name, p.treated, count(*) AS n
        FROM events e JOIN eligible p USING (customer_id)
        WHERE e.ts >= {HISTORY_START} AND e.ts < {CAMPAIGN}
          AND (event_name IN {PURCHASE} OR ({CATALOG}) OR ({PROMOTION}))
        GROUP BY e.customer_id, e.ts, e.event_name, p.treated
    """


def distribution_query(expression):
    return f"""
        SELECT treated, count(x), avg(x), stddev_samp(x), min(x),
            quantile_cont(x, .01), quantile_cont(x, .25), median(x),
            quantile_cont(x, .75), quantile_cont(x, .99), max(x),
            count(*) FILTER (WHERE x = 0)
        FROM (SELECT treated, {expression} AS x FROM eligible)
        GROUP BY treated ORDER BY treated DESC
    """


def smd(treated_mean, treated_sd, untreated_mean, untreated_sd):
    """Treated minus untreated, scaled by the square root of mean group variances."""
    pooled_sd = sqrt((treated_sd**2 + untreated_sd**2) / 2)
    return (treated_mean - untreated_mean) / pooled_sd if pooled_sd else None


def diagnostics(db):
    db.execute(f"CREATE TEMP TABLE eligible AS {eligibility_query()}")
    assert dict(db.execute("SELECT treated, count(*) FROM eligible GROUP BY treated").fetchall()) == EXPECTED
    assert db.execute("SELECT count(DISTINCT customer_id) FROM eligible").fetchone()[0] == sum(EXPECTED.values())
    db.execute(f"CREATE TEMP TABLE event_keys AS {repeated_keys_query()}")
    events = db.execute("""
        SELECT event_name, treated, sum(n), count(*) FILTER (WHERE n > 1),
            sum(n - 1), count(DISTINCT customer_id) FILTER (WHERE n > 1)
        FROM event_keys GROUP BY event_name, treated ORDER BY event_name, treated DESC
    """).fetchall()
    assert len(events) == len(EVENT_LABELS) * 2
    changes = []
    for title, column, condition in [
        ("Previous purchase events", "purchases", f"event_name IN {PURCHASE}"),
        ("Historical catalog events", "catalogs", "event_name = 'catalog_(mail)'"),
        ("Historical promotion events", "promotions", PROMOTION),
    ]:
        rows = db.execute(f"""
            WITH excess AS (
                SELECT customer_id, sum(n - 1) AS delta, sum(n) AS raw
                FROM event_keys WHERE {condition} GROUP BY customer_id
            ), compared AS (
                SELECT treated, {column} AS raw, coalesce(delta, 0) AS delta,
                    {column} = coalesce(excess.raw, 0) AS raw_reconciles
                FROM eligible LEFT JOIN excess USING (customer_id)
            )
            SELECT treated, count(*), sum(raw), sum(raw - delta),
                count(*) FILTER (WHERE delta > 0),
                avg(delta) FILTER (WHERE delta > 0),
                median(delta) FILTER (WHERE delta > 0),
                max(delta) FILTER (WHERE delta > 0), bool_and(raw_reconciles)
            FROM compared GROUP BY treated ORDER BY treated DESC
        """).fetchall()
        assert all(r[-1] and r[1] == EXPECTED[r[0]] and r[2] >= r[3] for r in rows)
        changes.extend((title, *r[:-1]) for r in rows)

    summaries, differences, plot_data = [], [], {}
    for label, expression in COVARIATES.items():
        rows = db.execute(distribution_query(expression)).fetchall()
        assert [r[0] for r in rows] == [True, False]
        assert all(r[1] == EXPECTED[r[0]] for r in rows)
        summaries.extend((label, *row) for row in rows)
        differences.append((label, smd(rows[0][2], rows[0][3], rows[1][2], rows[1][3])))
        width = 14 if expression in (COVARIATES["Shopping recency (days)"], COVARIATES["Observed tenure (days)"]) else 1
        histogram = db.execute(f"""
            SELECT treated, floor(({expression}) / {width})::INTEGER AS bin, count(*)
            FROM eligible GROUP BY treated, bin ORDER BY treated DESC, bin
        """).fetchall()
        assert sum(r[2] for r in histogram) == sum(EXPECTED.values())
        plot_data[label] = (width, histogram)

    tenure = db.execute(f"""
        WITH activity AS (
            SELECT e.customer_id, count(*) AS historical_events
            FROM events e SEMI JOIN eligible USING (customer_id)
            WHERE ts >= {HISTORY_START} AND ts < {CAMPAIGN}
            GROUP BY e.customer_id
        ), bins AS (
            SELECT *, {tenure_expression()} AS bin,
                coalesce(historical_events, 0) AS history_events
            FROM eligible LEFT JOIN activity USING (customer_id)
        )
        SELECT CASE WHEN grouping(treated) = 1 THEN 'overall'
                    WHEN treated THEN 'treated' ELSE 'untreated' END,
            bin, count(*), avg(history_events), median(history_events),
            avg(shopping_days), avg(purchases), avg(catalogs), avg(promotions)
        FROM bins GROUP BY GROUPING SETS ((treated, bin), (bin)) ORDER BY 1, 2
    """).fetchall()
    for group, n in [("overall", sum(EXPECTED.values())), ("treated", EXPECTED[True]), ("untreated", EXPECTED[False])]:
        assert sum(r[2] for r in tenure if r[0] == group) == n
    assert sum(r[2] for r in tenure if r[0] == "overall" and r[1] < 4) == 521609
    assert sum(r[2] for r in tenure if r[0] == "treated" and r[1] < 4) == 172057
    return events, changes, summaries, differences, tenure, plot_data


def plot_distributions(plot_data, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, (label, (width, rows)) in zip(axes.flat, plot_data.items()):
        bins = range(min(r[1] for r in rows), max(r[1] for r in rows) + 1)
        edges = [i * width for i in range(bins.start, bins.stop + 1)]
        for treated, color, legend in [(True, "#005f73", "Treated"), (False, "#a34b13", "Untreated")]:
            counts = {i: n for group, i, n in rows if group == treated}
            ax.stairs([100 * counts.get(i, 0) / EXPECTED[treated] for i in bins], edges,
                      color=color, label=legend, linewidth=1.8)
        ax.set_title(label)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.25)
    axes.flat[0].legend(frameon=False)
    fig.supylabel("Percent of customers within mailing group")
    fig.suptitle("Pretreatment covariate distributions · February 14, 2022 catalog campaign")
    fig.savefig(destination, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, help="New directory for aggregate CSVs and plot")
    out = parser.parse_args().output_directory
    start = perf_counter()
    before = SOURCE.stat()
    with TemporaryDirectory(prefix="fingerhut-e010-") as scratch, duckdb.connect() as db:
        db.execute("SET TimeZone = 'UTC'; SET threads = 2; SET memory_limit = '4 GB'")
        db.execute("SET temp_directory = ?", [scratch])
        db.read_parquet(str(SOURCE)).create_view("source_events")
        db.execute("""CREATE VIEW events AS
            SELECT customer_id, event_name, ed_id, event_timestamp::TIMESTAMPTZ AS ts FROM source_events
        """)
        events, changes, summaries, differences, tenure, plot_data = diagnostics(db)
        print("SQL seconds", round(perf_counter() - start, 2))
        out.mkdir()
        records = [
            ("repeated-keys", "event treated events repeated_groups excess_rows affected_customers",
             [(*r, 100*r[4]/r[2], 100*r[5]/EXPECTED[r[1]]) for r in events]),
            ("hypothetical-count-changes", "covariate treated customers raw_event_total collapsed_event_total affected mean_change median_change max_change",
             [(*r, 100*r[5]/r[2]) for r in changes]),
            ("distributions", "covariate treated customers mean sample_sd min p01 p25 median p75 p99 max zeros",
             [(*r, 100*r[-1]/r[2]) for r in summaries]),
            ("standardized-differences", "covariate smd", differences),
            ("tenure-intervals", "group interval_days customers mean_all_events median_all_events mean_shopping_days mean_purchases mean_catalogs mean_promotions",
             [(g, TENURE_LABELS[b], n, *stats, 100*n/(sum(EXPECTED.values()) if g == "overall" else EXPECTED[g == "treated"]))
              for g,b,n,*stats in tenure]),
        ]
        suffixes = {
            "repeated-keys": " excess_pct_of_events affected_pct_of_group",
            "hypothetical-count-changes": " affected_pct",
            "distributions": " zero_pct",
            "tenure-intervals": " group_pct",
        }
        for name, header, rows in records:
            with (out / f"{name}.csv").open("x", newline="") as file:
                writer = csv.writer(file)
                writer.writerow((header + suffixes.get(name, "")).split())
                writer.writerows(rows)
        os.environ["MPLCONFIGDIR"] = str(Path(scratch) / "matplotlib")
        plot_distributions(plot_data, out / "covariate-distributions.png")
    after = SOURCE.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns) == (after.st_ino,after.st_size,after.st_mtime_ns)
    print("total seconds", round(perf_counter() - start, 2))
    print("peak RSS MiB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1))


if __name__ == "__main__":
    main()
