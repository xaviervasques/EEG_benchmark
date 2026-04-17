# EEG Optim V4 Clean

This cleaned package is focused on the scientifically defensible part of the workflow for the paper:

1. ingest benchmark results
2. extract subject-level EEG features
3. build the meta-dataset
4. optimize compact pipeline portfolios
5. report benchmark-vs-portfolio retention

Removed from this clean version:
- family -> pipeline exploratory analysis
- subject-level meta-model / recommendation analysis

## Recommended run order

```bash
python -m pip install -e .

python scripts/00_ingest_benchmark_excels.py \
  --cho ./datasets/Cho_global.xlsx \
  --physionet ./datasets/Physionet_global.xlsx \
  --zhou ./datasets/Zhou_global.xlsx \
  --metric balanced_accuracy \
  --k-max 12 \
  --outdir ./outputs/00_benchmark

python scripts/01_extract_subject_eeg_features.py \
  --subjects-from ./outputs/00_benchmark/benchmark_subject_index.csv \
  --bands 8-15 8-30 \
  --outdir ./outputs/01_eeg_features

python scripts/02_build_meta_dataset.py \
  --benchmark-dir ./outputs/00_benchmark \
  --eeg-features ./outputs/01_eeg_features/subject_features_all.csv \
  --metric balanced_accuracy \
  --outdir ./outputs/02_meta

python scripts/03_optimize_portfolio.py \
  --meta-dir ./outputs/02_meta \
  --metric balanced_accuracy \
  --k-values 2 3 4 6 8 10 12 \
  --search topk_mean greedy greedy_diverse beam regret_greedy family_constrained submodular_coverage \
  --outdir ./outputs/03_portfolio

python scripts/05_make_summary_report.py \
  --benchmark-dir ./outputs/00_benchmark \
  --portfolio-dir ./outputs/03_portfolio \
  --outdir ./outputs/05_report
```

## Main outputs to inspect

- `outputs/03_portfolio/portfolio_summary.csv`
- `outputs/03_portfolio/portfolio_cv_results.csv`
- `outputs/03_portfolio/portfolio_selected_pipelines.csv`
- `outputs/03_portfolio/portfolio_family_summary.csv`
- `outputs/05_report/table_portfolio_summary.csv`
- `outputs/05_report/joined_summary.csv`

## Scientific focus

This package is intended to support the following paper claim:

> a compact portfolio of approximately 10--12 pipelines can retain a large fraction of the performance potential of the full benchmark, while drastically reducing the search space.

The removed analyses were exploratory and are intentionally excluded here to keep the code aligned with the strongest, most defensible result.
