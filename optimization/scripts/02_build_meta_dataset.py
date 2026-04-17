#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from eeg_meta_portfolio.utils import ensure_dir, write_json


def _target_columns() -> set[str]:
    cols = {"dataset", "subject", "band_label", "oracle_global_pipeline", "oracle_global_family", "oracle_global_score", "fixed_best_global_score_proxy", "top_family_1", "top_family_1_score", "top_family_2", "top_family_2_score"}
    for k in range(1, 11):
        cols.update({f"top{k}_pipelines", f"top{k}_scores", f"top{k}_set_oracle"})
    return cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", required=True, type=Path)
    ap.add_argument("--eeg-features", required=True, type=Path)
    ap.add_argument("--metric", default="balanced_accuracy")
    ap.add_argument("--outdir", required=True, type=Path)
    args = ap.parse_args()

    ensure_dir(args.outdir)
    bench = pd.read_parquet(args.benchmark_dir / "benchmark_long.parquet")
    eeg = pd.read_csv(args.eeg_features)
    targets = pd.read_csv(args.benchmark_dir / "oracle_targets.csv")

    eeg["subject"] = eeg["subject"].astype(str)
    targets["subject"] = targets["subject"].astype(str)
    bench["subject"] = bench["subject"].astype(str)
    bench["band_label"] = bench["band_label"].astype(str)

    meta_subjects = eeg.merge(targets, on=["dataset", "subject"], how="inner")

    bench = bench.merge(
        eeg[["dataset", "subject", "band_label"]].drop_duplicates(),
        on=["dataset", "subject", "band_label"],
        how="inner",
    )

    meta_subjects.to_csv(args.outdir / "meta_subject_table.csv", index=False)
    bench.to_parquet(args.outdir / "benchmark_long.parquet", index=False)

    write_json(
        {
            "metric": args.metric,
            "n_meta_rows": int(meta_subjects.shape[0]),
            "n_unique_subjects": int(meta_subjects[["dataset", "subject"]].drop_duplicates().shape[0]),
            "n_feature_columns": int(len([c for c in meta_subjects.columns if c not in _target_columns()])),
        },
        args.outdir / "meta_scope.json",
    )
    print(f"[done] meta dataset written to {args.outdir}")


if __name__ == "__main__":
    main()
