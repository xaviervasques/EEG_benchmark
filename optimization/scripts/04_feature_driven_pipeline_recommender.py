#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from eeg_meta_portfolio.meta import build_feature_matrix
from eeg_meta_portfolio.utils import ensure_dir


def make_selector_model(model_name: str, n_train_samples: int):
    if model_name == "logreg":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=42,
            )),
        ])

    if model_name == "rf":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ])

    if model_name == "extratrees":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=400,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ])

    if model_name == "knn":
        k = max(3, min(9, int(np.sqrt(max(n_train_samples, 1)))))
        if k % 2 == 0:
            k += 1
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(
                n_neighbors=k,
                weights="distance",
                metric="minkowski",
                p=2,
            )),
        ])

    if model_name == "svm":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="linear",
                class_weight="balanced",
                probability=False,
                random_state=42,
            )),
        ])

    raise ValueError(f"Unknown model_name={model_name}")


def _safe_mean(x: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce")
    return float(x.mean()) if x.notna().any() else float("nan")


def _subject_pipeline_matrix(
    bench: pd.DataFrame,
    dataset: str,
    band_label: str,
    metric: str,
) -> pd.DataFrame:
    sub = bench[
        (bench["dataset"] == dataset) &
        (bench["band_label"].astype(str) == str(band_label))
    ].copy()

    if metric not in sub.columns:
        raise ValueError(f"Metric '{metric}' not found in benchmark_long.parquet")

    wide = (
        sub.pivot_table(
            index="subject",
            columns="pipeline_id",
            values=metric,
            aggfunc="mean",
        )
        .sort_index()
    )
    wide.index = wide.index.astype(str)
    wide.columns = wide.columns.astype(str)
    return wide


def _get_candidate_pipelines(
    selected_df: pd.DataFrame,
    dataset: str,
    band_label: str,
    search_method: str,
    k: int,
    fold: int,
) -> List[str]:
    sub = selected_df[
        (selected_df["dataset"] == dataset) &
        (selected_df["band_label"].astype(str) == str(band_label)) &
        (selected_df["search_method"] == search_method) &
        (selected_df["k"] == k) &
        (selected_df["fold"] == fold)
    ].copy()

    if sub.empty:
        return []

    if "rank" in sub.columns:
        sub = sub.sort_values("rank")

    return sub["pipeline_id"].astype(str).tolist()


def _top1_labels_from_train_scores(
    train_scores: pd.DataFrame,
    candidate_pipelines: List[str],
) -> pd.Series:
    use_cols = [p for p in candidate_pipelines if p in train_scores.columns]
    if len(use_cols) < 2:
        return pd.Series(dtype=str)
    return train_scores[use_cols].idxmax(axis=1).astype(str)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True, type=Path,
                    help="Directory containing meta_subject_table.csv and benchmark_long.parquet")
    ap.add_argument("--portfolio-dir", required=True, type=Path,
                    help="Directory containing portfolio_selected_pipelines.csv")
    ap.add_argument("--metric", default="balanced_accuracy")
    ap.add_argument("--model", default="logreg",
                    choices=["logreg", "rf", "extratrees", "knn", "svm"])
    ap.add_argument("--search-methods", nargs="+", default=["topk_mean"])
    ap.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 4, 6, 8, 10, 12])
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--outdir", required=True, type=Path)
    args = ap.parse_args()

    ensure_dir(args.outdir)

    meta_subjects = pd.read_csv(args.meta_dir / "meta_subject_table.csv")
    bench = pd.read_parquet(args.meta_dir / "benchmark_long.parquet")
    selected = pd.read_csv(args.portfolio_dir / "portfolio_selected_pipelines.csv")

    meta_subjects["subject"] = meta_subjects["subject"].astype(str)
    bench["subject"] = bench["subject"].astype(str)
    selected["fold"] = selected["fold"].astype(int)

    rows = []

    dataset_band_groups = (
        meta_subjects[["dataset", "band_label", "subject"]]
        .drop_duplicates()
        .groupby(["dataset", "band_label"], dropna=False)
    )

    for (dataset, band_label), idx_df in dataset_band_groups:
        subjects = sorted(idx_df["subject"].astype(str).unique().tolist())
        if len(subjects) < 5:
            continue

        wide = _subject_pipeline_matrix(bench, dataset, band_label, args.metric)
        common_subjects = sorted(list(set(subjects) & set(wide.index.astype(str))))
        if len(common_subjects) < 5:
            continue

        meta_sub = meta_subjects[
            (meta_subjects["dataset"] == dataset) &
            (meta_subjects["band_label"].astype(str) == str(band_label)) &
            (meta_subjects["subject"].isin(common_subjects))
        ].copy()

        if meta_sub.empty:
            continue

        X_all = build_feature_matrix(meta_sub)
        X_all.index = meta_sub["subject"].astype(str).values

        splitter = ShuffleSplit(
            n_splits=args.n_splits,
            test_size=args.test_size,
            random_state=args.random_state,
        )

        subject_array = np.array(common_subjects)

        for fold_idx, (tr, te) in enumerate(splitter.split(subject_array), start=1):
            train_subjects = subject_array[tr].tolist()
            test_subjects = subject_array[te].tolist()

            train_scores_full = wide.loc[train_subjects]
            test_scores_full = wide.loc[test_subjects]

            global_train_means = train_scores_full.mean(axis=0)
            best_global_pipeline = str(global_train_means.idxmax())

            for search_method in args.search_methods:
                for k in args.k_values:
                    candidates = _get_candidate_pipelines(
                        selected, dataset, band_label, search_method, k, fold_idx
                    )
                    if len(candidates) < 2:
                        continue

                    train_labels = _top1_labels_from_train_scores(train_scores_full, candidates)
                    if train_labels.empty or train_labels.nunique() < 2:
                        continue

                    keep_train = [s for s in train_subjects if s in train_labels.index]
                    if len(keep_train) < 4:
                        continue

                    X_train = X_all.loc[keep_train]
                    y_train = train_labels.loc[keep_train].astype(str)
                    X_test = X_all.loc[test_subjects]

                    model = make_selector_model(args.model, n_train_samples=len(keep_train))
                    model.fit(X_train, y_train)

                    y_pred = pd.Series(
                        model.predict(X_test),
                        index=X_test.index.astype(str),
                        name="predicted_pipeline",
                    )

                    candidate_cols = [p for p in candidates if p in test_scores_full.columns]

                    for subj in test_subjects:
                        subj_scores = test_scores_full.loc[subj]

                        pred_pipe = str(y_pred.loc[subj])
                        pred_score = float(subj_scores.get(pred_pipe, np.nan))

                        oracle_in_set = float(subj_scores[candidate_cols].max())
                        best_pipe_in_set = str(subj_scores[candidate_cols].idxmax())

                        global_score = float(subj_scores.get(best_global_pipeline, np.nan))

                        rows.append({
                            "dataset": dataset,
                            "band_label": band_label,
                            "fold": fold_idx,
                            "search_method": search_method,
                            "k": k,
                            "selector_model": args.model,
                            "subject": subj,
                            "predicted_pipeline": pred_pipe,
                            "best_pipeline_within_portfolio": best_pipe_in_set,
                            "best_global_pipeline": best_global_pipeline,
                            "predicted_pipeline_score": pred_score,
                            "oracle_in_set_score": oracle_in_set,
                            "best_global_pipeline_score": global_score,
                            "selection_exact_match": int(pred_pipe == best_pipe_in_set),
                        })

    out = pd.DataFrame(rows)
    out.to_csv(args.outdir / "feature_driven_recommendations.csv", index=False)

    if not out.empty:
        summary = (
            out.groupby(
                ["dataset", "band_label", "search_method", "k", "selector_model"],
                dropna=False,
            )
            .agg(
                n_subjects=("subject", "count"),
                predicted_score_mean=("predicted_pipeline_score", _safe_mean),
                oracle_in_set_mean=("oracle_in_set_score", _safe_mean),
                best_global_score_mean=("best_global_pipeline_score", _safe_mean),
                exact_match_rate=("selection_exact_match", "mean"),
            )
            .reset_index()
        )

        summary["oracle_recovery_ratio"] = (
            summary["predicted_score_mean"] /
            summary["oracle_in_set_mean"].replace(0, np.nan)
        )
        summary["gain_vs_best_global"] = (
            summary["predicted_score_mean"] - summary["best_global_score_mean"]
        )

        summary.to_csv(args.outdir / "feature_driven_recommendation_summary.csv", index=False)

    print(f"[done] wrote results to {args.outdir}")


if __name__ == "__main__":
    main()