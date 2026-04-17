from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .utils import numeric_frame


def make_model(name: str, n_train_samples: int, multilabel: bool = False):
    name = name.lower()
    if name == "logreg":
        class_weight = "balanced" if n_train_samples >= 12 else None
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight=class_weight, solver="lbfgs")),
        ])
    if name == "rf":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1, class_weight="balanced_subsample")),
        ])
    if name == "extratrees":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced")),
        ])
    if name == "knn":
        n_neighbors = max(1, min(7, int(n_train_samples)))
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance")),
        ])
    raise ValueError(f"Unknown model: {name}")


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return numeric_frame(df, drop={
        "dataset", "subject", "band_label",
        "oracle_global_pipeline", "oracle_global_score",
        "top1_pipelines", "top1_scores", "top1_set_oracle",
        "top2_pipelines", "top2_scores", "top2_set_oracle",
        "top3_pipelines", "top3_scores", "top3_set_oracle",
        "top4_pipelines", "top4_scores", "top4_set_oracle",
        "top5_pipelines", "top5_scores", "top5_set_oracle",
        "top6_pipelines", "top6_scores", "top6_set_oracle",
        "top7_pipelines", "top7_scores", "top7_set_oracle",
        "top8_pipelines", "top8_scores", "top8_set_oracle",
        "top9_pipelines", "top9_scores", "top9_set_oracle",
        "top10_pipelines", "top10_scores", "top10_set_oracle",
    })


def encode_topk_targets(pipeline_lists: pd.Series, candidate_pipelines: list[str]) -> np.ndarray:
    pipe_to_idx = {p: i for i, p in enumerate(candidate_pipelines)}
    Y = np.zeros((len(pipeline_lists), len(candidate_pipelines)), dtype=int)
    for row_idx, value in enumerate(pipeline_lists.astype(str)):
        pipes = [p for p in value.split("||") if p in pipe_to_idx]
        for p in pipes:
            Y[row_idx, pipe_to_idx[p]] = 1
    return Y


def top1_targets_from_scores(score_frame: pd.DataFrame, candidate_pipelines: list[str]) -> np.ndarray:
    score_frame = score_frame[candidate_pipelines].copy()
    return np.asarray([candidate_pipelines.index(p) for p in score_frame.idxmax(axis=1)], dtype=int)
