"""Compare the D-018 propensity specifications without reading outcomes."""
import argparse
import csv
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from scripts.phase6_propensity import (
    COVARIATES, DESTINATION, EXPECTED, QUANTILES, SCHEMA, balance_row,
    effective_size, ett_weights, fit_logistic, logistic_probabilities, separation_certificate,
)

ZERO_COLUMNS = (1, 2, 3, 4)
ADDED_ZEROS = (3, 4)
QUADRATICS = (0, 4)
MODEL_TERMS = {"M0": (), "M1": ADDED_ZEROS, "M2": ADDED_ZEROS}


def design_matrix(raw, model):
    columns = [raw]
    if MODEL_TERMS[model]:
        columns.append((raw[:, MODEL_TERMS[model]] == 0).astype(float))
    if model == "M2":
        columns.append(raw[:, QUADRATICS] ** 2)
    features = np.column_stack(columns)
    return np.column_stack((np.ones(len(raw)), (features - features.mean(axis=0)) / features.std(axis=0)))


def failed_covariates(balance):
    return [row[0] for row in balance if row[0] in COVARIATES and (row[-1] is None or abs(row[-1]) >= .1)]


def indicator_support(raw, treated, model):
    rows = []
    for i in MODEL_TERMS[model]:
        active = raw[:, i] == 0
        a, b = int(np.sum(active & treated)), int(np.sum(active & ~treated))
        # An active indicator confined to one group gives a one-sided direction.
        rows.append((f"{COVARIATES[i]} = 0", a, b, (a == 0) != (b == 0)))
    return rows


def evaluate(raw, treated, model):
    x = design_matrix(raw, model)
    beta, steps, loss, score, information = fit_logistic(x, treated)
    eta = x @ beta
    p = logistic_probabilities(eta)
    w = ett_weights(treated, eta)
    assert np.all(np.isfinite(w) & (w > 0)) and np.all(w[treated] == 1)
    assert np.allclose(w[~treated], p[~treated] / (1 - p[~treated]), rtol=1e-10)
    certificate, rank, multiplier, residual = separation_certificate(x, treated, eta)
    eigenvalues = np.linalg.eigvalsh(information)
    fit = (steps, loss, score, float(eigenvalues[0]), float(eigenvalues[-1]/eigenvalues[0]),
           certificate, int(rank), multiplier, residual)
    balance = [balance_row(name, raw[:, i], treated, w) for i, name in enumerate(COVARIATES)]
    balance += [balance_row(f"{COVARIATES[i]} = 0", (raw[:, i] == 0).astype(float), treated, w)
                for i in ZERO_COLUMNS]
    # Also evaluate both quadratic terms under M0 and M1 for a common reference.
    balance += [balance_row(f"{COVARIATES[i]} squared", raw[:, i] ** 2, treated, w) for i in QUADRATICS]
    overlap = []
    for flag in (True, False):
        v, other = p[treated == flag], p[treated != flag]
        overlap.append((flag, len(v), *np.quantile(v, QUANTILES),
                        int(np.sum(v < other.min())), int(np.sum(v > other.max())),
                        int(np.sum(v > .95)), int(np.sum(v > .99))))
    controls = np.sort(w[~treated])
    total = controls.sum()
    weights = (len(controls), total, *np.quantile(controls, QUANTILES))
    concentration = []
    for share in (.001, .01, .05):
        n = int(np.ceil(share*len(controls)))
        concentration.append((share, n, float(controls[-n:].sum()/total)))
    ess = effective_size(controls)
    return {
        "fit": [fit], "balance": balance, "overlap": overlap, "weights": [weights],
        "concentration": concentration, "ess": [(ess, ess/len(controls))],
        "indicator_support": indicator_support(raw, treated, model),
    }


def plot_comparison(results, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    baseline = results["M0"]["balance"]
    y = np.arange(len(baseline))
    ax.scatter([abs(row[-2]) for row in baseline], y, marker="x", color="#444444", label="Before weighting")
    styles = [("M0", "o", "#6c5791"), ("M1", "D", "#a34b13"), ("M2", "^", "#005f73")]
    for model, marker, color in styles:
        if model in results:
            values = [abs(row[-1]) for row in results[model]["balance"]]
            ax.scatter(values, y, marker=marker, color=color, label=f"{model} weighted", alpha=.85)
    ax.axvline(.1, color="#555555", linestyle="--", linewidth=1, label="0.10 reference")
    ax.axhline(5.5, color="#bbbbbb", linewidth=1)
    ax.set_yticks(y, [row[0].replace("_", " ") for row in baseline])
    ax.invert_yaxis()
    ax.set(xlabel="Absolute standardized mean difference", title="Pretreatment balance by propensity model")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(destination, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    out = parser.parse_args().output_directory
    start = perf_counter()
    before = DESTINATION.stat()
    with duckdb.connect() as db:
        db.read_parquet(str(DESTINATION)).create_view("analytical")
        assert [(r[0], r[1]) for r in db.execute("DESCRIBE analytical").fetchall()] == SCHEMA
        assert db.execute("SELECT count(*), count(DISTINCT customer_id) FROM analytical").fetchone() == (608162, 608162)
        data = db.execute(f"SELECT treatment, {', '.join(COVARIATES)} FROM analytical").fetchnumpy()
    assert not any(np.ma.is_masked(values) for values in data.values())
    assert dict(zip(*np.unique(data["treatment"], return_counts=True))) == EXPECTED
    treated = data["treatment"] == 1
    raw = np.column_stack([data[name] for name in COVARIATES])
    assert np.all(np.isfinite(raw))
    results = {"M0": evaluate(raw, treated, "M0")}
    baseline = results["M0"]
    assert np.allclose([r[-1] for r in baseline["balance"][:6]],
                       [-.1007153688,.0632982668,-.0016234866,.0006319098,-.1567951885,-.0973001208],
                       atol=1e-9, rtol=0)
    assert np.isclose(baseline["ess"][0][0], 14569.8161863, atol=1e-5, rtol=0)
    results["M1"] = evaluate(raw, treated, "M1")
    failures_m1 = failed_covariates(results["M1"]["balance"])
    print("M1 fails approved balance threshold for", failures_m1, flush=True)
    if failures_m1:
        print("Proceeding to M2 on the existing D-017C threshold", flush=True)
        results["M2"] = evaluate(raw, treated, "M2")
    for model, result in results.items():
        assert all(np.isclose(r[-2], baseline["balance"][i][-2]) for i, r in enumerate(result["balance"]))
        print(model, "failed approved balance", failed_covariates(result["balance"]))
        for name, rows in result.items():
            print(model, name, rows, flush=True)
    out.mkdir()
    quantiles = ["min","p01","p05","p25","median","p75","p95","p99","p99_9","max"]
    headers = {
        "fit": ["steps","mean_log_loss","max_mean_abs_score","min_information_eigenvalue",
                "information_condition","no_separation_certificate","rank","min_positive_multiplier","certificate_residual"],
        "balance": ["covariate","treated_mean","untreated_mean","weighted_untreated_mean","smd_before","smd_after"],
        "overlap": ["treated","n",*quantiles,"below_other_min","above_other_max","above_0_95","above_0_99"],
        "weights": ["untreated_n","weight_sum",*quantiles],
        "concentration": ["upper_fraction","customers","weight_mass_fraction"],
        "ess": ["untreated_ess","relative_untreated_ess"],
        "indicator_support": ["indicator","treated_active","untreated_active","one_sided_direction"],
    }
    for key, header in headers.items():
        with (out / f"{key}.csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["model", *header])
            for model, result in results.items():
                writer.writerows((model, *row) for row in result[key])
    with TemporaryDirectory(prefix="fingerhut-mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        plot_comparison(results, out / "comparative-love-plot.png")
    after = DESTINATION.stat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns)
    print("RUNTIME", perf_counter()-start, "RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)


if __name__ == "__main__":
    main()
