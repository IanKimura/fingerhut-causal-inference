
# Fingerhut Causal Inference

## Project Overview

- Course: UCLA STATS 420 — Causal Inference
- Quarter: Fall 2026
- Dataset: Fingerhut Customer Journeys

## Research Question

To be determined following initial data exploration.

## Development Stack

- Python 3.12
- uv
- DuckDB
- Parquet
- Pandas
- Jupyter Notebooks
- Matplotlib
- Seaborn
- Git and GitHub

## Repository Structure

| Directory | Purpose |
|---|---|
| data/raw/ | Original datasets |
| data/processed/ | Processed datasets and cached results |
| scripts/ | Data processing scripts |
| notebooks/ | Interactive analysis |
| src/ | Reusable helper functions |
| references/ | Local course materials |
| notes/ | Research notes and decisions |
| outputs/figures/ | Generated figures |
| outputs/tables/ | Generated tables |

## Environment Setup

Install uv and synchronize the project dependencies:

```bash
uv sync
```

## Development Approach

The project follows a hybrid development workflow:

- Python scripts for computationally expensive data processing.
- DuckDB for large-scale data operations.
- Parquet for reusable intermediate datasets.
- Jupyter Notebooks for interactive statistical analysis.

## Course References

https://dplecko.com/ci420/

## Data Availability

Raw and processed datasets are excluded from version control.

## AI Usage

AI assistance follows the official course academic integrity
policy. Agent instructions and restrictions are documented
in AGENTS.md.

## Project Status

Development environment setup and initial data exploration.
