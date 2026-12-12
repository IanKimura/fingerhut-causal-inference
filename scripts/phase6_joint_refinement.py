"""D-022: fit only joint M1 and compare with saved outcome-blinded baselines."""
import argparse
import csv
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from scripts.build_joint_exposure_dataset import DESTINATION, JOINT_SCHEMA, plot_overlap
from scripts.phase6_propensity import COVARIATES
from scripts.phase6_refinements import evaluate, failed_covariates, plot_comparison

MODELED = (*COVARIATES, "catalog_count = 0", "promotion_count = 0")


def baseline_comparison(catalog_directory, joint_m0, joint_m1):
    def read(name):
        with (catalog_directory / f"{name}.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    original_fit, = read("fit")
    original_treated, = [r for r in read("overlap") if r["treated"] == "True"]
    original_weights, = [r for r in read("weights") if r["treated"] == "False"]
    original_mass = [float(r["weight_mass_fraction"]) for r in read("concentration")]
    original_balance = {r["covariate"].replace(" (supplementary)", ""): float(r["smd_after"])
                        for r in read("balance")}
    summary = [("Catalog-only M0 (E-012)", int(original_fit["iterations"]),
                int(original_treated["above_other_max"]), float(original_weights["max"]),
                *original_mass, float(original_fit["untreated_ess"]),
                float(original_fit["relative_untreated_ess"]),
                sum(abs(original_balance[v]) < .1 for v in COVARIATES),
                sum(abs(original_balance[v]) < .1 for v in MODELED))]
    balances = [("Catalog-only M0 (E-012)", name, original_balance[name]) for name in MODELED]
    for label, result in [("Joint M0 (E-016)", joint_m0), ("Joint M1 (E-017)", joint_m1)]:
        lookup = {r[0]: r[-1] for r in result["balance"]}
        treated, = [r for r in result["overlap"] if r[0]]
        summary.append((label, result["fit"][0][0], treated[-3], result["weights"][0][-1],
                        *(r[2] for r in result["concentration"]), *result["ess"][0],
                        sum(abs(lookup[v]) < .1 for v in COVARIATES),
                        sum(abs(lookup[v]) < .1 for v in MODELED)))
        balances.extend((label, name, lookup[name]) for name in MODELED)
    return summary, balances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--catalog-m0", type=Path, required=True, help="Saved E-012 aggregate directory")
    parser.add_argument("--joint-m0", type=Path, required=True, help="Saved E-016 diagnostics.json")
    args = parser.parse_args()
    out = args.output_directory
    if os.path.lexists(out):
        raise FileExistsError(out)
    start = perf_counter()
    before = DESTINATION.stat()
    with args.joint_m0.open() as file:
        joint_m0 = json.load(file)
    with duckdb.connect() as db:
        db.read_parquet(str(DESTINATION)).create_view("analytical")
        assert [(r[0], r[1]) for r in db.execute("DESCRIBE analytical").fetchall()] == JOINT_SCHEMA
        groups = db.execute("""
            SELECT promotion_exposure,catalog_exposure,treatment,count(*),count(DISTINCT customer_id)
            FROM analytical GROUP BY 1,2,3 ORDER BY 1
        """).fetchall()
        assert groups == [(0,0,0,432137,432137),(1,1,1,167029,167029)]
        assert db.execute("SELECT count(DISTINCT customer_id) FROM analytical").fetchone() == (599166,)
        data = db.execute(f"SELECT treatment,{', '.join(COVARIATES)} FROM analytical").fetchnumpy()
    assert not any(np.ma.is_masked(v) for v in data.values())
    treated = data["treatment"] == 1
    raw = np.column_stack([data[c] for c in COVARIATES])
    assert np.all(np.isfinite(raw))
    result = evaluate(raw, treated, "M1")
    # Ensure the directly compared M0 report has the same group sizes and marginal input summaries.
    assert [(r[0],r[1]) for r in result["overlap"]] == [(r[0],r[1]) for r in joint_m0["overlap"]]
    for old,new in zip(joint_m0["balance"], result["balance"], strict=True):
        assert old[0] == new[0] and np.allclose([*old[1:3],old[-2]], [*new[1:3],new[-2]], atol=1e-12, rtol=0)
    print("modeled primary failures", failed_covariates(result["balance"]))
    for name, rows in result.items():
        print(name, rows, flush=True)
    summary, balances = baseline_comparison(args.catalog_m0, joint_m0, result)
    out.mkdir()
    with (out / "joint-m1-diagnostics.json").open("x") as f:
        json.dump(result, f, indent=2, default=lambda value: value.item())
    for name, header, rows in [
        ("model-comparison", ["model","newton_steps","treated_above_untreated_max","max_untreated_weight",
            "top_0_1pct_mass","top_1pct_mass","top_5pct_mass","ess","relative_ess","primary_pass","all_eight_pass"], summary),
        ("balance-comparison", ["model","term","weighted_smd"], balances),
    ]:
        with (out / f"{name}.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    with TemporaryDirectory(prefix="fingerhut-mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        plot_comparison({"M0": joint_m0, "M1": result}, out / "joint-love-plot.png")
        plot_overlap(result["overlap"], out / "joint-m1-overlap.png")
    after = DESTINATION.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns) == (after.st_ino,after.st_size,after.st_mtime_ns)
    print("comparison", summary)
    print("elapsed seconds", round(perf_counter()-start,2), "peak RSS MiB",
          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,1))


if __name__ == "__main__":
    main()
