"""E-018 outcome construction, fixed ETT estimates, and customer bootstrap."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from scripts.build_joint_exposure_dataset import DESTINATION as BLINDED, JOINT_SCHEMA
from scripts.phase6_audit import CAMPAIGN, FOLLOWUP_END, SHOPPING, SOURCE
from scripts.phase6_propensity import COVARIATES, ett_weights, fit_logistic
from scripts.phase6_refinements import design_matrix

DESTINATION = Path("data/processed/joint_exposure_with_outcome.parquet")
SEED = 20261209
REPLICATES = 1000
WORKERS = 4
PILOT = 12


def outcome_query():
    return f"""
        WITH reactivated AS (
            SELECT DISTINCT customer_id FROM events SEMI JOIN blinded USING(customer_id)
            WHERE event_name IN {SHOPPING} AND ts > {CAMPAIGN} AND ts <= {FOLLOWUP_END}
        )
        SELECT blinded.*, CAST(reactivated.customer_id IS NOT NULL AS TINYINT) AS outcome
        FROM blinded LEFT JOIN reactivated USING(customer_id)
    """


def rates(treated, outcome, weights):
    """Weights may include ordinary customer bootstrap multiplicities."""
    a, b = weights[treated], weights[~treated]
    if not (np.all(np.isfinite(weights)) and a.sum() > 0 and b.sum() > 0):
        raise ValueError("nonfinite weights or empty weighted exposure group")
    treated_rate = np.average(outcome[treated], weights=a)
    untreated_rate = np.average(outcome[~treated], weights=b)
    return float(treated_rate), float(untreated_rate), float(treated_rate-untreated_rate)


def refit_bootstrap(x, treated, multiplicities, start):
    """Newton on the frequency-weighted likelihood, equivalent to sampled rows."""
    sign = np.where(treated, 1., -1.)
    beta = start.copy()
    n = multiplicities.sum()
    if multiplicities[treated].sum() == 0 or multiplicities[~treated].sum() == 0:
        raise ValueError("resample has an empty treatment group")
    for iteration in range(51):
        eta = x @ beta
        tail = np.exp(-np.abs(eta))
        denom = 1 + tail
        a = multiplicities * np.where(sign*eta >= 0, tail/denom, 1/denom)
        signed_score = x.T @ (sign*a)
        curvature = multiplicities * tail / denom**2
        info = x.T @ (x * curvature[:, None])
        if np.max(np.abs(signed_score))/n <= 1e-10:
            eig = np.linalg.eigvalsh(info/n)
            if eig[0] <= 0:
                raise ValueError("nonpositive observed information")
            # Positive balanced signed rows over the sampled support certify no separation.
            correction = 1 - sign*(x @ np.linalg.solve(x.T @ (x * a[:, None]), signed_score))
            residual = np.max(np.abs(x.T @ (sign*a*correction)))/a.sum()
            if not (np.all(correction[multiplicities > 0] > 1e-8)
                    and np.all(a[multiplicities > 0] > 0) and residual < 1e-12):
                raise ValueError("no-separation certificate failed")
            return beta, iteration, float(eig[0])
        direction = np.linalg.solve(info, signed_score)
        loss = multiplicities @ np.logaddexp(0, -sign*eta)
        step = 1.
        for _ in range(25):
            trial = beta + step*direction
            if multiplicities @ np.logaddexp(0, -sign*(x @ trial)) <= loss + n*1e-15:
                beta = trial
                break
            step /= 2
        else:
            raise RuntimeError("Newton line search failed")
    raise RuntimeError("Newton score tolerance not reached")


def build(db, staged):
    db.read_parquet(str(BLINDED)).create_view("blinded")
    db.read_parquet(str(SOURCE)).create_view("events_source")
    db.execute("""CREATE VIEW events AS SELECT customer_id,event_name,
               event_timestamp::TIMESTAMPTZ AS ts FROM events_source""")
    db.execute(f"COPY ({outcome_query()} ORDER BY customer_id) TO ? (FORMAT PARQUET, COMPRESSION SNAPPY)", [str(staged)])
    db.read_parquet(str(staged)).create_view("written")
    schema = [(r[0],r[1]) for r in db.execute("DESCRIBE written").fetchall()]
    assert schema == [*JOINT_SCHEMA, ("outcome","TINYINT")], schema
    count, unique, bad = db.execute("""
        SELECT count(*),count(DISTINCT customer_id),
            count(*) FILTER(WHERE outcome IS NULL OR outcome NOT IN (0,1))
        FROM written
    """).fetchone()
    assert (count,unique,bad) == (599166,599166,0)
    assert db.execute("SELECT treatment,count(*) FROM written GROUP BY 1 ORDER BY 1").fetchall() == [(0,432137),(1,167029)]
    columns = ", ".join(c for c,_ in JOINT_SCHEMA)
    for left,right in [("written","blinded"),("blinded","written")]:
        assert db.execute(f"SELECT count(*) FROM (SELECT {columns} FROM {left} EXCEPT ALL SELECT {columns} FROM {right})").fetchone()[0] == 0
    crosscheck = db.execute(f"""
        SELECT count(*) FROM written w
        WHERE outcome <> CAST(EXISTS (SELECT 1 FROM events e WHERE e.customer_id=w.customer_id
            AND e.ts>{CAMPAIGN} AND e.ts<={FOLLOWUP_END} AND e.event_name IN {SHOPPING}) AS TINYINT)
    """).fetchone()[0]
    assert crosscheck == 0
    return db.execute(f"SELECT treatment,outcome,{', '.join(COVARIATES)} FROM written ORDER BY customer_id").fetchnumpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    out = args.output_directory
    if os.path.lexists(out) or os.path.lexists(DESTINATION):
        raise FileExistsError("Report directory and outcome-inclusive destination must both be new")
    start = perf_counter()
    inputs = (SOURCE, BLINDED, Path("data/processed/analytical_dataset.parquet"))
    before = [(s.st_ino,s.st_size,s.st_mtime_ns) for s in (p.stat() for p in inputs)]
    with TemporaryDirectory(prefix=".outcome-build-",dir=DESTINATION.parent) as scratch, duckdb.connect() as db:
        db.execute("SET TimeZone='UTC'; SET threads=2; SET memory_limit='4 GB'")
        db.execute("SET temp_directory = ?", [str(Path(scratch) / "spill")])
        staged = Path(scratch) / DESTINATION.name
        data = build(db, staged)
        os.link(staged, DESTINATION)
    print("Outcome build validated", round(perf_counter()-start,2), "seconds", DESTINATION.stat().st_size, "bytes", flush=True)
    treated = data["treatment"] == 1
    outcome = data["outcome"]
    raw = np.column_stack([data[c] for c in COVARIATES])
    point = {"Unadjusted TV": rates(treated,outcome,np.ones(len(raw)))}
    for model in ("M0","M1"):
        x = design_matrix(raw,model)
        beta, _, _, _, _ = fit_logistic(x,treated)
        eta = x @ beta
        weights = ett_weights(treated,eta)
        point[model] = rates(treated,outcome,weights)
        assert np.isclose(weights[~treated].sum(), {"M0":158830.02747969143,"M1":165348.72291243525}[model], rtol=1e-10)
    print("POINT", point, flush=True)
    out.mkdir()
    (out/"point-estimates.json").write_text(json.dumps(point,indent=2)+"\n")
    seeds = np.random.SeedSequence(SEED).spawn(REPLICATES)

    def replicate(i):
        try:
            rng = np.random.default_rng(seeds[i])
            sampled = rng.integers(0,len(x),size=len(x))
            multiplicities = np.bincount(sampled,minlength=len(x))
            fitted, steps, eig = refit_bootstrap(x,treated,multiplicities,beta)
            _, _, estimate = rates(treated,outcome,multiplicities*ett_weights(treated,x @ fitted))
            if not np.isfinite(estimate):
                raise ValueError("nonfinite estimate")
            return i+1,estimate,steps,eig,""
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as error:
            return i+1,None,None,None,f"{type(error).__name__}: {error}"

    boot_start = perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool, (out/"bootstrap.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["replication","ett","newton_updates","minimum_information_eigenvalue","failure"])
        for lo,hi in [(0,PILOT), *((i,min(i+40,REPLICATES)) for i in range(PILOT,REPLICATES,40))]:
            batch = list(pool.map(replicate,range(lo,hi)))
            writer.writerows(batch)
            file.flush()
            results.extend(batch)
            elapsed = perf_counter()-boot_start
            failures = [r for r in batch if r[-1]]
            print("BOOTSTRAP PROGRESS",len(results),"seconds",round(elapsed,2),"failures",failures,flush=True)
            if failures:
                raise RuntimeError("Stopped after bootstrap refit failure for human review")
            if lo == 0:
                estimate = elapsed * REPLICATES / PILOT
                print("Estimated bootstrap seconds",round(estimate,1),flush=True)
                if estimate > 900:
                    raise RuntimeError("Pilot projects more than 15 minutes; stopped for human review")
    values = np.array([r[1] for r in results])
    assert len(values) == REPLICATES and np.all(np.isfinite(values))
    summary = {"seed": SEED, "successful": len(values), "failures": 0,
               "bootstrap_se": float(values.std(ddof=1)), "percentile_ci": np.quantile(values,[.025,.975]).tolist(),
               "refit_steps_min_max": [min(r[2] for r in results),max(r[2] for r in results)],
               "min_information_eigenvalue": min(r[3] for r in results),
               "elapsed_seconds": perf_counter()-start,
               "bootstrap_seconds": perf_counter()-boot_start,
               "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20}
    assert before == [(s.st_ino,s.st_size,s.st_mtime_ns) for s in (p.stat() for p in inputs)]
    (out/"bootstrap-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("BOOTSTRAP FINAL",summary,flush=True)


if __name__ == "__main__":
    main()
