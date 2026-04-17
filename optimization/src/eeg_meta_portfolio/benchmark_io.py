from __future__ import annotations

from pathlib import Path
import pandas as pd

from .utils import ensure_dir, safe_subject


REQUIRED_COLUMNS = [
    "dataset",
    "subject",
    "pipeline_id",
    "balanced_accuracy",
    "accuracy",
    "roc_auc",
    "f1",
    "precision",
    "recall",
    "feature_name",
    "feature_family",
    "scaler_name",
    "classifier_name",
    "classifier_family",
    "band_label",
    "fmin",
    "fmax",
    "csp_components",
    "expected_feature_dim",
]


def read_benchmark_excel(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="raw")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")
    df = df.copy()
    df["subject"] = df["subject"].map(safe_subject)
    df["band_label"] = df["band_label"].astype(str)
    return df


def dedupe_benchmark_rows(df: pd.DataFrame, metric: str = "balanced_accuracy") -> pd.DataFrame:
    out = df.sort_values(["dataset", "subject", "pipeline_id", metric], ascending=[True, True, True, False])
    return out.drop_duplicates(["dataset", "subject", "pipeline_id"], keep="first").reset_index(drop=True)


def build_subject_index(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["dataset", "subject"]
    add = [c for c in ["channels", "n_sessions", "samples"] if c in df.columns]
    return df[cols + add].drop_duplicates().sort_values(cols).reset_index(drop=True)


def build_oracle_targets(df: pd.DataFrame, metric: str = "balanced_accuracy", k_max: int = 4) -> pd.DataFrame:
    ordered = df.sort_values(["dataset", "subject", metric], ascending=[True, True, False]).copy()

    rows = []
    for (dataset, subject), sdf in ordered.groupby(["dataset", "subject"], sort=False):
        sdf = sdf.reset_index(drop=True)
        fixed_best_global_score = float(sdf.groupby("pipeline_id")[metric].mean().max())
        fam_best = sdf.groupby("feature_family")[metric].max().sort_values(ascending=False)
        row = {
            "dataset": dataset,
            "subject": subject,
            "oracle_global_pipeline": sdf.loc[0, "pipeline_id"],
            "oracle_global_family": str(sdf.loc[0, "feature_family"]),
            "oracle_global_score": float(sdf.loc[0, metric]),
            "fixed_best_global_score_proxy": fixed_best_global_score,
        }
        fams = fam_best.index.astype(str).tolist()
        scores = fam_best.astype(float).tolist()
        row["top_family_1"] = fams[0] if fams else ""
        row["top_family_1_score"] = float(scores[0]) if scores else 0.0
        row["top_family_2"] = fams[1] if len(fams) > 1 else ""
        row["top_family_2_score"] = float(scores[1]) if len(scores) > 1 else 0.0
        for k in range(1, k_max + 1):
            topk = sdf.head(k)
            row[f"top{k}_pipelines"] = "||".join(topk["pipeline_id"].astype(str).tolist())
            row[f"top{k}_scores"] = "||".join(topk[metric].round(8).astype(str).tolist())
            row[f"top{k}_set_oracle"] = float(topk[metric].max())
        rows.append(row)
    return pd.DataFrame(rows)


def build_pipeline_registry(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "dataset",
        "pipeline_id",
        "feature_name",
        "feature_family",
        "scaler_name",
        "classifier_name",
        "classifier_family",
        "band_label",
        "fmin",
        "fmax",
        "csp_components",
        "expected_feature_dim",
    ]
    return df[cols].drop_duplicates().sort_values(["dataset", "pipeline_id"]).reset_index(drop=True)


def save_benchmark_bundle(df: pd.DataFrame, outdir: Path, metric: str = "balanced_accuracy", k_max: int = 4) -> None:
    ensure_dir(outdir)
    dedup = dedupe_benchmark_rows(df, metric=metric)
    dedup.to_parquet(outdir / "benchmark_long.parquet", index=False)
    dedup.to_csv(outdir / "benchmark_long.csv", index=False)
    build_subject_index(dedup).to_csv(outdir / "benchmark_subject_index.csv", index=False)
    build_pipeline_registry(dedup).to_csv(outdir / "pipeline_registry.csv", index=False)
    build_oracle_targets(dedup, metric=metric, k_max=k_max).to_csv(outdir / "oracle_targets.csv", index=False)
