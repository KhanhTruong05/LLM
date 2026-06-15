# Sentiment Drift Analysis and Public Opinion Trend Forecasting on Twitter/X

Graduation project for collecting Twitter/X posts, labeling sentiment data, benchmarking sentiment models, detecting sentiment drift, forecasting public opinion trends, and presenting results in a Streamlit dashboard.

## Goals

- Crawl public Twitter/X data with `snscrape` or `twikit`.
- Clean and normalize noisy social media text.
- Support manual labeling workflows for sentiment datasets.
- Benchmark multiple sentiment models with reproducible metrics.
- Detect sentiment drift across time windows.
- Forecast future public opinion trends.
- Visualize findings through an interactive Streamlit dashboard.

## Project Structure

```text
data/
  raw/          # Original crawled Twitter/X data
  processed/    # Cleaned and feature-ready datasets
  labeled/      # Human-labeled sentiment datasets
notebooks/      # Exploration, experiments, and reports-in-progress
src/            # Reusable Python package code
dashboard/      # Streamlit dashboard source
reports/        # Written analysis and graduation report assets
outputs/
  figures/      # Generated plots and dashboard images
  metrics/      # Evaluation, drift, and forecasting metrics
```

## Main Components

- `src/crawling`: Twitter/X collection adapters.
- `src/preprocessing`: text cleaning, normalization, deduplication, and feature preparation.
- `src/labeling`: utilities for manual labeling exports and quality checks.
- `src/modeling`: sentiment model training, inference, and benchmarking.
- `src/drift`: sentiment drift detection over time.
- `src/forecasting`: public opinion trend forecasting.
- `dashboard`: Streamlit app and dashboard-specific helpers.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Configuration

Project paths, crawler settings, preprocessing options, model configuration, drift windows, forecasting horizon, and dashboard defaults live in `config.yaml`.

All paths are relative to the project root. Avoid hardcoded absolute paths in scripts and notebooks.

## Development Notes

- Keep data files out of git unless they are tiny samples.
- Put reusable code in `src` and keep notebooks focused on exploration.
- Save generated plots to `outputs/figures`.
- Save evaluation results to `outputs/metrics`.
- Document experiments clearly enough that they can be repeated.
