"""D-021 build and E-016 initial M0 diagnostics, with no outcome column or reads."""
import argparse
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from scripts.build_analytical_dataset import DESTINATION as ORIGINAL, SCHEMA
from scripts.phase6_audit import SOURCE
from scripts.phase6_combined_exposure import (
    BASELINE, PROVISIONAL_HISTORY_START, baseline_query, exposure_query,
)
from scripts.phase6_propensity import COVARIATES, QUANTILES
from scripts.phase6_refinements import evaluate, failed_covariates, plot_comparison
from scripts.phase6_support_audit import COARSE_COUNTS, grouped_count

DESTINATION = Path("data/processed/joint_exposure_analytical.parquet")
EXPECTED = {(0, 0): 432137, (0, 1): 18, (1, 0): 28, (1, 1): 167029}
JOINT_SCHEMA = [SCHEMA[0], ("promotion_exposure", "TINYINT"),
                ("catalog_exposure", "TINYINT"), SCHEMA[1], *SCHEMA[3:]]


def classify_query():
    return f"""
        SELECT b.customer_id, CAST(coalesce(e.feb11_promos,0)>0 AS TINYINT) AS promotion_exposure,
            CAST(coalesce(e.feb14_catalogs,0)>0 AS TINYINT) AS catalog_exposure,
            {', '.join('b.' + c for c in COVARIATES)}
        FROM baseline b LEFT JOIN exposures e USING(customer_id)
    """


def concordant_query():
    return f"""
        SELECT customer_id,promotion_exposure,catalog_exposure,promotion_exposure AS treatment,
            {', '.join(COVARIATES)}
        FROM classified WHERE promotion_exposure=catalog_exposure
    """


def build(db, staged):
    db.read_parquet(str(SOURCE)).create_view("source_events")
    db.execute("""CREATE TEMP VIEW events AS SELECT customer_id,event_name,ed_id,
                    event_timestamp::TIMESTAMPTZ AS ts FROM source_events""")
    db.execute("CREATE TEMP TABLE baseline AS " + baseline_query(BASELINE, PROVISIONAL_HISTORY_START))
    db.execute("CREATE TEMP TABLE exposures AS " + exposure_query())
    db.execute("CREATE TEMP TABLE classified AS " + classify_query())
    groups = db.execute("""
        SELECT promotion_exposure, catalog_exposure, count(*)
        FROM classified GROUP BY 1,2 ORDER BY 1,2
    """).fetchall()
    print("all eligible exposure groups", groups, flush=True)
    actual = {(p,c): n for p,c,n in groups}
    assert actual == EXPECTED, f"Exposure count discrepancy: expected {EXPECTED}, observed {actual}"
    db.execute(f"COPY ({concordant_query()} ORDER BY customer_id) TO ? (FORMAT PARQUET, COMPRESSION SNAPPY)", [str(staged)])
    db.read_parquet(str(staged)).create_view("written")
    schema = [(r[0],r[1]) for r in db.execute("DESCRIBE written").fetchall()]
    assert schema == JOINT_SCHEMA
    validity = db.execute("""
        SELECT count(*), count(DISTINCT customer_id),
            count(*) FILTER(WHERE customer_id IS NULL OR trim(customer_id)=''
                OR treatment IS NULL OR treatment NOT IN(0,1)
                OR promotion_exposure IS DISTINCT FROM treatment OR catalog_exposure IS DISTINCT FROM treatment
                OR shopping_recency IS NULL OR NOT isfinite(shopping_recency) OR shopping_recency<60
                OR observed_tenure IS NULL OR NOT isfinite(observed_tenure) OR observed_tenure<shopping_recency
                OR shopping_frequency IS NULL OR shopping_frequency NOT BETWEEN 0 AND 365
                OR purchase_count IS NULL OR purchase_count<0 OR catalog_count IS NULL OR catalog_count<0
                OR promotion_count IS NULL OR promotion_count<0)
        FROM written
    """).fetchone()
    assert validity == (599166,599166,0), validity
    for left,right in [("SELECT * FROM written", concordant_query()), (concordant_query(), "SELECT * FROM written")]:
        assert db.execute(f"SELECT count(*) FROM ({left} EXCEPT ALL {right})").fetchone()[0] == 0
    counts = db.execute("SELECT treatment,count(*) FROM written GROUP BY 1 ORDER BY 1").fetchall()
    assert counts == [(0,432137),(1,167029)], counts
    print("verified output", schema, counts, "excluded", [(p,c,n) for p,c,n in groups if p != c])
    return groups


def support_summary(db):
    grids = {
        "fine": "floor(shopping_recency/15), floor(observed_tenure/30), shopping_frequency, purchase_count, catalog_count, promotion_count",
        "coarse": ", ".join(["floor(shopping_recency/30)", "floor(observed_tenure/60)"] +
                           [grouped_count(c, cuts) for c,cuts in COARSE_COUNTS.items()]),
    }
    result = {}
    for name, keys in grids.items():
        row = db.execute(f"""
            WITH cells AS (SELECT treatment,count(*) FILTER(WHERE treatment=0) OVER(PARTITION BY {keys}) AS controls FROM written)
            SELECT count(*) FILTER(WHERE controls=0), count(*) FILTER(WHERE controls BETWEEN 1 AND 4),
                count(*) FILTER(WHERE controls>=5) FROM cells WHERE treatment=1
        """).fetchone()
        assert sum(row) == 167029
        result[name] = row
    return result


def plot_overlap(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for row in rows:
        exposed = row[0]
        ax.plot(row[2:2+len(QUANTILES)], np.array(QUANTILES)*100, marker=".",
                label="Both" if exposed else "Neither")
    ax.set(xlabel="Estimated probability of joint recorded exposure",
           ylabel="Empirical percentile", xlim=(0,1), ylim=(0,100),
           title="Propensity score quantiles by exposure group")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(destination, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, help="New directory for aggregate reports")
    out = parser.parse_args().output_directory
    if os.path.lexists(DESTINATION) or os.path.lexists(out):
        raise FileExistsError("The analytical destination and report directory must both be new")
    start = perf_counter()
    originals = (SOURCE, ORIGINAL)
    before = [(s.st_ino,s.st_size,s.st_mtime_ns) for s in (p.stat() for p in originals)]
    with TemporaryDirectory(prefix=".joint-build-",dir=DESTINATION.parent) as scratch, duckdb.connect() as db:
        db.execute("SET TimeZone='UTC'; SET threads=2; SET memory_limit='4 GB'")
        db.execute("SET temp_directory = ?", [str(Path(scratch) / "spill")])
        staged = Path(scratch) / DESTINATION.name
        groups = build(db, staged)
        print("Build and verification seconds", round(perf_counter()-start,2))
        support = support_summary(db)
        data = db.execute(f"SELECT treatment,{', '.join(COVARIATES)} FROM written").fetchnumpy()
        assert not any(np.ma.is_masked(v) for v in data.values())
        treated = data["treatment"] == 1
        raw = np.column_stack([data[c] for c in COVARIATES])
        result = evaluate(raw, treated, "M0")
        failures = failed_covariates(result["balance"])
        assert [(s.st_ino,s.st_size,s.st_mtime_ns) for s in (p.stat() for p in originals)] == before
        out.mkdir()
        with (out / "diagnostics.json").open("x") as f:
            json.dump({"exposure_groups": groups, "support": support, "failed_covariates": failures,
                       **result}, f, indent=2, default=lambda value: value.item())
        os.environ["MPLCONFIGDIR"] = str(Path(scratch) / "matplotlib")
        plot_comparison({"M0": result}, out / "love-plot.png")
        plot_overlap(result["overlap"], out / "propensity-overlap.png")
        os.link(staged, DESTINATION)
    for label, rows in result.items():
        print(label, rows)
    print("support", support, "failed covariates", failures)
    print("output bytes", DESTINATION.stat().st_size)
    print("elapsed seconds", round(perf_counter()-start,2), "peak RSS MiB",
          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,1))


if __name__ == "__main__":
    main()
