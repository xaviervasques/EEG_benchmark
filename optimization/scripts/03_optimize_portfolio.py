#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import ShuffleSplit

from eeg_meta_portfolio.portfolio import (
    beam_portfolio,
    family_constrained_greedy_portfolio,
    greedy_diverse_portfolio,
    greedy_portfolio,
    regret_greedy_portfolio,
    submodular_coverage_portfolio,
    topk_mean_portfolio,
)
from eeg_meta_portfolio.utils import ensure_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True, type=Path)
    ap.add_argument("--metric", default="balanced_accuracy")
    ap.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 4, 6, 8, 10, 12])
    ap.add_argument("--search", nargs="+", default=["topk_mean", "greedy", "greedy_diverse", "beam", "regret_greedy", "family_constrained", "submodular_coverage"])
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--outdir", required=True, type=Path)
    args = ap.parse_args()

    ensure_dir(args.outdir)
    bench = pd.read_parquet(args.meta_dir / "benchmark_long.parquet")
    subjects = pd.read_csv(args.meta_dir / "meta_subject_table.csv")
    pipe_registry = bench[["dataset", "band_label", "pipeline_id", "feature_family", "classifier_name", "scaler_name"]].drop_duplicates()

    all_rows = []
    selected_rows = []
    family_rows = []
    for (ds, band_label), sdf in subjects.groupby(["dataset", "band_label"]):
        perf_ds = bench[(bench["dataset"] == ds) & (bench["band_label"] == band_label)].copy()
        wide = perf_ds.pivot_table(index="subject", columns="pipeline_id", values=args.metric, aggfunc="mean")
        common = sorted(set(sdf["subject"].astype(str)) & set(wide.index.astype(str)))
        if len(common) < 3:
            continue
        wide.index = wide.index.astype(str)
        wide = wide.loc[common]
        pipe_to_family = dict(pipe_registry[(pipe_registry["dataset"] == ds) & (pipe_registry["band_label"] == band_label)][["pipeline_id", "feature_family"]].drop_duplicates().values.tolist())
        test_n = max(1, int(round(len(common) * args.test_fraction)))
        splitter = ShuffleSplit(n_splits=args.n_splits, test_size=test_n, random_state=args.random_state)

        for k in args.k_values:
            for search_method in args.search:
                for fold, (tr_idx, te_idx) in enumerate(splitter.split(common), start=1):
                    train_subjects = [common[i] for i in tr_idx]
                    test_subjects = [common[i] for i in te_idx]
                    train_wide = wide.loc[train_subjects].copy()
                    test_wide = wide.loc[test_subjects].copy()

                    train_wide = train_wide.loc[:, train_wide.notna().any(axis=0)]
                    test_wide = test_wide.reindex(columns=train_wide.columns)
                    if train_wide.shape[1] < min(k, 2):
                        continue

                    if search_method == "greedy":
                        res = greedy_portfolio(train_wide, k=k)
                    elif search_method == "greedy_diverse":
                        res = greedy_diverse_portfolio(train_wide, k=k)
                    elif search_method == "beam":
                        res = beam_portfolio(train_wide, k=k)
                    elif search_method == "topk_mean":
                        res = topk_mean_portfolio(train_wide, k=k)
                    elif search_method == "regret_greedy":
                        res = regret_greedy_portfolio(train_wide, k=k)
                    elif search_method == "family_constrained":
                        res = family_constrained_greedy_portfolio(train_wide, pipeline_to_family=pipe_to_family, k=k)
                    elif search_method == "submodular_coverage":
                        res = submodular_coverage_portfolio(train_wide, k=k)
                    else:
                        raise ValueError(f"Unknown search method: {search_method}")

                    selected = res.selected_pipelines
                    test_sub = test_wide[selected]
                    oracle_in_set = float(test_sub.max(axis=1, skipna=True).mean())
                    fixed_best_in_set = float(test_sub.mean(axis=0, skipna=True).max())
                    full_oracle = float(test_wide.max(axis=1, skipna=True).mean())
                    fixed_best_global = float(test_wide.mean(axis=0, skipna=True).max())
                    families = [pipe_to_family.get(p, 'unknown') for p in selected]

                    all_rows.append({
                        "dataset": ds,
                        "band_label": band_label,
                        "fold": fold,
                        "k": k,
                        "search_method": search_method,
                        "n_train_subjects": len(train_subjects),
                        "n_test_subjects": len(test_subjects),
                        "oracle_in_set": oracle_in_set,
                        "fixed_best_in_set": fixed_best_in_set,
                        "oracle_global_test": full_oracle,
                        "fixed_best_global_test": fixed_best_global,
                        "oracle_retention_ratio": oracle_in_set / max(full_oracle, 1e-12),
                        "fixed_vs_global_ratio": fixed_best_in_set / max(fixed_best_global, 1e-12),
                        "train_objective": res.objective,
                        "train_coverage_gain": res.coverage_gain,
                        "train_redundancy": res.redundancy,
                        "train_regret_mean": res.regret_mean,
                        "train_regret_p90": res.regret_p90,
                        "n_unique_families": len(set(families)),
                        "selected_pipelines": "||".join(selected),
                        "selected_families": "||".join(families),
                    })
                    for rank, pipe in enumerate(selected, start=1):
                        selected_rows.append({
                            "dataset": ds,
                            "band_label": band_label,
                            "fold": fold,
                            "k": k,
                            "search_method": search_method,
                            "rank": rank,
                            "pipeline_id": pipe,
                            "feature_family": pipe_to_family.get(pipe, 'unknown'),
                        })
                    fam_scores = test_sub.copy()
                    fam_scores.columns = [pipe_to_family.get(p, 'unknown') for p in fam_scores.columns]
                    fam_scores = fam_scores.T.groupby(level=0).max().T
                    family_rows.append({
                        "dataset": ds,
                        "band_label": band_label,
                        "fold": fold,
                        "k": k,
                        "search_method": search_method,
                        "oracle_family_in_set": float(fam_scores.max(axis=1, skipna=True).mean()),
                        "fixed_best_family_in_set": float(fam_scores.mean(axis=0, skipna=True).max()),
                    })

    detail = pd.DataFrame(all_rows)
    detail.to_csv(args.outdir / "portfolio_cv_results.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(args.outdir / "portfolio_selected_pipelines.csv", index=False)
    pd.DataFrame(family_rows).to_csv(args.outdir / "portfolio_family_cv_results.csv", index=False)

    if not detail.empty:
        summary = detail.groupby(["dataset", "band_label", "k", "search_method"], dropna=False)[[
            "oracle_in_set", "fixed_best_in_set", "oracle_global_test", "fixed_best_global_test",
            "oracle_retention_ratio", "fixed_vs_global_ratio", "train_objective", "train_coverage_gain",
            "train_redundancy", "train_regret_mean", "train_regret_p90", "n_train_subjects", "n_test_subjects", "n_unique_families"
        ]].mean().reset_index()
        summary.to_csv(args.outdir / "portfolio_summary.csv", index=False)
    fam_detail = pd.DataFrame(family_rows)
    if not fam_detail.empty:
        fam_summary = fam_detail.groupby(["dataset", "band_label", "k", "search_method"], dropna=False)[["oracle_family_in_set", "fixed_best_family_in_set"]].mean().reset_index()
        fam_summary.to_csv(args.outdir / "portfolio_family_summary.csv", index=False)
    print(f"[done] portfolio optimization results written to {args.outdir}")


if __name__ == "__main__":
    main()
