#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from eeg_meta_portfolio.utils import ensure_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", required=False, type=Path)
    ap.add_argument("--portfolio-dir", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    args = ap.parse_args()

    ensure_dir(args.outdir)

    portfolio = pd.read_csv(args.portfolio_dir / "portfolio_summary.csv")
    portfolio.to_csv(args.outdir / "table_portfolio_summary.csv", index=False)

    joined = portfolio.copy()

    if args.benchmark_dir is not None and (args.benchmark_dir / "oracle_targets.csv").exists():
        oracle = pd.read_csv(args.benchmark_dir / "oracle_targets.csv")

        fixed_col = None
        if "fixed_global_score" in oracle.columns:
            fixed_col = "fixed_global_score"
        elif "fixed_best_global_score_proxy" in oracle.columns:
            fixed_col = "fixed_best_global_score_proxy"

        group_cols = ["dataset"]
        if "band_label" in oracle.columns:
            group_cols = ["dataset", "band_label"]

        agg_dict = {"oracle_global_score": "mean"}
        if fixed_col is not None:
            agg_dict[fixed_col] = "mean"

        bench_ref = oracle.groupby(group_cols, dropna=False).agg(agg_dict).reset_index()

        if fixed_col is not None and fixed_col != "fixed_best_global_score":
            bench_ref = bench_ref.rename(columns={fixed_col: "fixed_best_global_score"})

        joined = joined.merge(bench_ref, on=group_cols, how="left")

        if "oracle_global_score" in joined.columns:
            joined["oracle_retention_vs_bundle"] = (
                joined["oracle_in_set"] / joined["oracle_global_score"].clip(lower=1e-12)
            )
            joined["oracle_gap_vs_bundle"] = joined["oracle_global_score"] - joined["oracle_in_set"]

        if "fixed_best_global_score" in joined.columns:
            joined["fixed_vs_global_bundle_ratio"] = (
                joined["fixed_best_in_set"] / joined["fixed_best_global_score"].clip(lower=1e-12)
            )
            joined["fixed_gain_vs_global"] = joined["fixed_best_in_set"] - joined["fixed_best_global_score"]

    if {"oracle_in_set", "fixed_best_in_set"}.issubset(joined.columns):
        joined["portfolio_gain_potential"] = joined["oracle_in_set"] - joined["fixed_best_in_set"]

    joined.to_csv(args.outdir / "joined_summary.csv", index=False)
    print(f"[done] report tables written to {args.outdir}")


if __name__ == "__main__":
    main()
