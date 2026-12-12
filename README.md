# Fingerhut marketing and shopping reactivation

UCLA STATS 420, Fall 2026. This project studies 14-day shopping reactivation among previously engaged, inactive customers. The exploratory analysis began with the February 14, 2022 catalog mailing. It found that nearly all eligible catalog recipients also had a February 11 promotion, which motivated the final comparison of both recorded exposures versus neither. The primary estimate is the effect on the treated (ETT) risk difference using normalized inverse propensity weighting. Joint assignment and customer receipt are unverified.

## Setup and data

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run all commands from the repository root.

```bash
uv sync --locked
uv run --locked python -B -m pytest -q -p no:cacheprovider
```

Obtain the original Fingerhut export from the course materials or instructor and place it at `data/raw/export.csv`. Source and derived customer data are Git-ignored. The verified export contains 64,911,906 records. Use the verified `data/processed/export.parquet` if you already have it, or build it from the course CSV with the first command below. The conversion also checks every parsed field and row position before publishing the Parquet file.

## Execution order

The commands below assume a fresh run. The builders protect existing Parquet files from overwrite, and diagnostic scripts require new output directories. Use different run directories when repeating a diagnostic. On the original Mac, the full 1,000-replication bootstrap took about 77 seconds.

```bash
# Verified source, if needed
uv run --locked python -m scripts.prepare_export

# Initial catalog question and the evidence for changing the treatment definition
uv run --locked python -m scripts.campaign_feasibility
uv run --locked python -m scripts.build_analytical_dataset
uv run --locked python -m scripts.phase6_propensity outputs/runs/e012
uv run --locked python -m scripts.phase6_support_audit
uv run --locked python -m scripts.phase6_combined_exposure

# Revised population, fixed propensity models, and final estimate
uv run --locked python -m scripts.build_joint_exposure_dataset outputs/runs/e016
uv run --locked python -m scripts.phase6_joint_refinement outputs/runs/e017 \
  --catalog-m0 outputs/runs/e012 --joint-m0 outputs/runs/e016/diagnostics.json
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --locked python -m scripts.phase6_joint_estimation outputs/runs/e018
uv run --locked python -m scripts.evalue outputs/runs/e018/point-estimates.json

# Regenerate the report figures from the saved aggregate diagnostics
uv run --locked python -m scripts.make_report_figures \
  --joint-m0 outputs/runs/e016/diagnostics.json \
  --joint-m1 outputs/runs/e017/joint-m1-diagnostics.json \
  --output-directory outputs/runs/report-figures
```

For the earlier data-quality and pretreatment checks, run `scripts.phase6_audit` and `scripts.phase6_diagnostics` as modules, passing a new output directory to the latter. The historical rejected catalog-only refinements can be reproduced with `scripts.phase6_refinements` and a new output directory. The final run uses the approved joint M1 model, with joint M0 as the specification comparison. The supplementary E-value is a point calculation because the saved bootstrap draws are risk differences.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Source preparation, exploratory audits, analytical builds, fixed-model estimation, sensitivity calculation, and figure generation |
| `tests/` | Synthetic tests for parsing, eligibility, outcomes, model fitting, weighting, and bootstrap arithmetic |
| `outputs/figures/` | Report PDFs for covariate balance and propensity overlap |
| `pyproject.toml`, `uv.lock`, `.python-version` | Environment specification and locked dependencies |
