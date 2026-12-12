"""Outcome-blinded D-017 propensity fit and ETT weight diagnostics."""
import argparse
import csv
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from scripts.build_analytical_dataset import DESTINATION, DISTRIBUTION_COLUMNS, SCHEMA
from scripts.phase6_diagnostics import EXPECTED

COVARIATES = tuple(DISTRIBUTION_COLUMNS.values())
QUANTILES = [0, .01, .05, .25, .5, .75, .95, .99, .999, 1]


def logistic_probabilities(eta):
    return np.exp(-np.logaddexp(0, -eta))


def fit_logistic(x, treated):
    """Unpenalized Newton fit from an intercept-only starting point."""
    signed = np.where(treated, 1, -1)
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(np.mean(treated) / np.mean(~treated))
    for iteration in range(51):
        eta = x @ beta
        abs_residual = logistic_probabilities(-signed * eta)
        score = x.T @ (signed * abs_residual) / len(x)
        curvature = logistic_probabilities(eta) * logistic_probabilities(-eta)
        information = x.T @ (x * curvature[:, None]) / len(x)
        loss = np.mean(np.logaddexp(0, -signed * eta))
        if np.max(np.abs(score)) <= 1e-10:
            return beta, iteration, float(loss), float(np.max(np.abs(score))), information
        direction = np.linalg.solve(information, score)
        step = 1.
        for _ in range(25):
            candidate = beta + step * direction
            if np.mean(np.logaddexp(0, -signed * (x @ candidate))) <= loss + 1e-15:
                beta = candidate
                break
            step /= 2
        else:
            raise RuntimeError("Unpenalized fit failed the Newton line search")
    raise RuntimeError("Unpenalized fit failed to reach the score tolerance")


def separation_certificate(x, treated, eta):
    """Check for a positive, numerically balanced combination of signed rows."""
    signed_x = x * np.where(treated, 1, -1)[:, None]
    a = logistic_probabilities(np.where(treated, -eta, eta))
    gram = signed_x.T @ (signed_x * a[:, None])
    rank = np.linalg.matrix_rank(gram)
    if rank != x.shape[1]:
        return False, rank, None, None
    adjustment = 1 - signed_x @ np.linalg.solve(gram, signed_x.T @ a)
    corrected = a * adjustment
    residual = float(np.max(np.abs(signed_x.T @ corrected)) / np.sum(a))
    minimum = float(np.min(adjustment))
    return bool(np.all(corrected > 0) and minimum > 1e-8 and residual < 1e-12), rank, minimum, residual


def ett_weights(treated, eta):
    # exp(log odds) equals e/(1-e), without subtracting a rounded probability from 1.
    return np.where(treated, 1., np.exp(eta))


def effective_size(w):
    return float(w.sum() ** 2 / (w @ w))


def balance_row(name, values, treated, w):
    a, b = values[treated], values[~treated]
    mean_a, mean_b = a.mean(), b.mean()
    weighted_b = np.average(b, weights=w[~treated])
    scale = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    smds = ((mean_a - mean_b)/scale, (mean_a - weighted_b)/scale) if scale else (None, None)
    return (name, mean_a, mean_b, weighted_b, *smds)


def plot_diagnostics(out, propensity, treated, balance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    bins = np.linspace(0, 1, 51)
    for flag, label, color in [(True,"Treated","#005f73"), (False,"Untreated","#a34b13")]:
        counts, _ = np.histogram(propensity[treated == flag], bins)
        ax.stairs(counts / counts.sum() * 100, bins, label=label, color=color, linewidth=1.8)
    ax.set(xlabel="Estimated probability of recorded mailing", ylabel="Percent within group",
           title="Propensity score overlap")
    ax.legend(frameon=False)
    fig.savefig(out / "propensity-overlap.png", dpi=155)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    rows = [row for row in balance if row[-1] is not None]
    labels = [row[0].replace("_", " ") for row in rows]
    positions = np.arange(len(rows))
    ax.scatter([abs(row[-2]) for row in rows], positions, label="Before", marker="o", color="#a34b13")
    ax.scatter([abs(row[-1]) for row in rows], positions, label="After ETT weighting", marker="D", color="#005f73")
    ax.axvline(.1, color="#555555", linestyle="--", linewidth=1, label="0.10 reference")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(xlabel="Absolute standardized mean difference", title="Pretreatment balance")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "love-plot.png", dpi=155)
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
        assert db.execute("SELECT count(*), count(DISTINCT customer_id) FROM analytical").fetchone() == (608162,608162)
        data = db.execute(f"SELECT treatment, {', '.join(COVARIATES)} FROM analytical").fetchnumpy()
    assert not any(np.ma.is_masked(values) for values in data.values())
    assert dict(zip(*np.unique(data["treatment"], return_counts=True))) == EXPECTED
    treated = data["treatment"] == 1
    raw = np.column_stack([data[name] for name in COVARIATES])
    assert np.all(np.isfinite(raw))
    center, scale = raw.mean(axis=0), raw.std(axis=0)
    assert np.all(scale > 0)
    # Re-express the same unpenalized main-effects model for numerical conditioning.
    x = np.column_stack((np.ones(len(raw)), (raw - center) / scale))
    beta, iterations, loss, score, information = fit_logistic(x, treated)
    eta = x @ beta
    p = logistic_probabilities(eta)
    w = ett_weights(treated, eta)
    assert np.all(np.isfinite(w) & (w > 0)) and np.all(w[treated] == 1)
    assert np.allclose(w[~treated], p[~treated] / (1 - p[~treated]), rtol=1e-10)
    certificate = separation_certificate(x, treated, eta)
    balance = [balance_row(name, raw[:, j], treated, w) for j, name in enumerate(COVARIATES)]
    # Zero versus positive is supplementary for the four count covariates.
    balance += [balance_row(f"{COVARIATES[j]} = 0 (supplementary)", (raw[:, j] == 0).astype(float),
                            treated, w) for j in range(1, 5)]
    print("FIT", iterations, loss, score, np.linalg.eigvalsh(information).tolist(), certificate)
    print("BALANCE", balance)
    overlap = []
    for flag in (True, False):
        v, opposite = p[treated == flag], p[treated != flag]
        row = (flag, len(v), *np.quantile(v, QUANTILES), int(np.sum(v < opposite.min())),
               int(np.sum(v > opposite.max())), int(np.sum(v > .95)), int(np.sum(v > .99)))
        overlap.append(row)
    print("OVERLAP", overlap)
    weight_rows = [(flag, int(np.sum(treated == flag)), float(w[treated == flag].sum()),
                    *np.quantile(w[treated == flag], QUANTILES)) for flag in (True, False)]
    print("WEIGHTS", weight_rows)
    controls = np.sort(w[~treated])
    mass = [(share, int(np.ceil(share*len(controls))),
             float(controls[-int(np.ceil(share*len(controls))):].sum()/controls.sum()))
            for share in (.001, .01, .05)]
    ess = effective_size(controls)
    print("STABILITY", ess, ess/len(controls), float(controls.max()/controls.sum()), mass)
    out.mkdir()
    percentile_names = ["min","p01","p05","p25","median","p75","p95","p99","p99_9","max"]
    exports = [
        ("balance", ["covariate","treated_mean","untreated_mean","weighted_untreated_mean","smd_before","smd_after"], balance),
        ("overlap", ["treated","n",*percentile_names,"below_other_min","above_other_max","above_0_95","above_0_99"], overlap),
        ("weights", ["treated","n","weight_sum",*percentile_names], weight_rows),
        ("concentration", ["upper_fraction","customers","weight_mass_fraction"], mass),
        ("fit", ["iterations","mean_log_loss","max_mean_abs_score","information_condition",
                 "no_separation_certificate","rank","min_positive_multiplier","certificate_residual",
                 "untreated_ess","relative_untreated_ess"],
         [(iterations,loss,score,np.linalg.cond(information),*certificate,ess,ess/len(controls))]),
    ]
    for name, header, rows in exports:
        with (out / f"{name}.csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
    with TemporaryDirectory(prefix="fingerhut-mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        plot_diagnostics(out, p, treated, balance)
    after = DESTINATION.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns) == (after.st_ino,after.st_size,after.st_mtime_ns)
    print("RUNTIME", perf_counter()-start, "RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)


if __name__ == "__main__":
    main()
