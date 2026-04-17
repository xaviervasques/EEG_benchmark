#!/usr/bin/env python3
"""
Revised MOABB benchmark runner for Zhou2016.

Compatible with MOABB 1.4.x:
- scoring configured on the paradigm
- no multi-metric scorer passed to WithinSessionEvaluation

Key features:
- within-session LeftRightImagery evaluation
- multiple metrics run sequentially (accuracy, balanced_accuracy, roc_auc, f1, precision, recall)
- chunked execution with checkpoint/resume
- subject-level raw outputs persisted incrementally
- pipeline registry with metadata
- clean consolidated CSV outputs after each chunk
- snapshots written after each chunk to reduce risk from long interrupted runs

python Zhou.py --max-subjects 2 --start-chunk 1 --end-chunk 1 --metrics balanced_accuracy --coherence-verbose 1
python Zhou.py --resume
python Zhou.py --chunk-size 1 --start-chunk X --end-chunk X --metrics balanced_accuracy --coherence-verbose 2

"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------
# Local cache dirs for MNE / MOABB
# ---------------------------------
BASE_CACHE = Path.home()
MNE_DATA_DIR = BASE_CACHE / "mne_data"
MOABB_RESULTS_DIR = BASE_CACHE / "moabb_results"

MNE_DATA_DIR.mkdir(parents=True, exist_ok=True)
MOABB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

os.environ["MNE_DATA"] = str(MNE_DATA_DIR)
os.environ["MOABB_RESULTS"] = str(MOABB_RESULTS_DIR)

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    PowerTransformer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier

from scipy.signal import coherence

from moabb.datasets import Zhou2016
from moabb.evaluations import WithinSessionEvaluation
from moabb.paradigms import LeftRightImagery
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from mne.decoding import CSP

try:
    from pyeeg import hfd as pyeeg_hfd
except Exception:
    pyeeg_hfd = None


# -----------------------------
# Feature transformers
# -----------------------------

class ChannelwiseFunctionFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, funcs):
        self.funcs = funcs

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        n_epochs, n_channels, _ = X.shape
        rows = []
        for epoch in X:
            feats = []
            for ch in range(n_channels):
                s = epoch[ch]
                for _, fn in self.funcs:
                    try:
                        feats.append(float(fn(s)))
                    except Exception:
                        feats.append(np.nan)
            rows.append(feats)
        arr = np.asarray(rows, dtype=float)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr


def _hjorth_mobility(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    dx = np.diff(x, prepend=x[0])
    tp = np.sum(x ** 2) + 1e-12
    m2 = np.mean(dx ** 2)
    return float(np.sqrt(m2 / tp))


def _hjorth_complexity(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    dx = np.diff(x, prepend=x[0])
    ddx = np.diff(dx, prepend=dx[0])
    m2 = np.mean(dx ** 2) + 1e-12
    m4 = np.mean(ddx ** 2)
    tp = np.sum(x ** 2) + 1e-12
    return float(np.sqrt((m4 * tp) / (m2 ** 2)))


def _svd_entropy(x: np.ndarray, tau: int = 2, emb: int = 10) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x) - (emb - 1) * tau
    if n <= 1:
        return 0.0
    mat = np.column_stack([x[i:i + n] for i in range(0, emb * tau, tau)])
    s = np.linalg.svd(mat, compute_uv=False)
    s = s / (np.sum(s) + 1e-12)
    return float(-np.sum(s * np.log(s + 1e-12)))


def _hurst_rs(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 20:
        return 0.5
    y = np.cumsum(x - np.mean(x))
    r = np.max(y) - np.min(y)
    s = np.std(x) + 1e-12
    if r <= 0 or s <= 0:
        return 0.5
    return float(np.log(r / s + 1e-12) / np.log(len(x)))


def _hfd(x: np.ndarray, kmax: int = 10) -> float:
    if pyeeg_hfd is not None:
        try:
            return float(pyeeg_hfd(x, kmax))
        except Exception:
            pass

    x = np.asarray(x, dtype=float)
    n = len(x)
    lk = []
    k_values = range(1, kmax + 1)
    for k in k_values:
        lm = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if len(idx) < 2:
                continue
            ll = np.sum(np.abs(np.diff(x[idx])))
            scale = (n - 1) / (((len(idx) - 1) * k) + 1e-12)
            lm.append(ll * scale)
        lk.append(np.mean(lm) if lm else 1e-12)

    coeffs = np.polyfit(
        np.log(1.0 / np.array(list(k_values))),
        np.log(np.array(lk) + 1e-12),
        1,
    )
    return float(coeffs[0])


class InstantaneousCoherenceTangentSpace(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        cache_dir: Optional[str] = None,
        nperseg_cap: int = 128,
        use_cache: bool = True,
        verbose: int = 0,
    ):
        self.cache_dir = cache_dir
        self.nperseg_cap = nperseg_cap
        self.use_cache = use_cache
        self.verbose = verbose
        self.ts_ = TangentSpace()

    def fit(self, X, y=None):
        mats = self._coherence_mats(X)
        self.ts_.fit(mats, y)
        return self

    def transform(self, X):
        mats = self._coherence_mats(X)
        return self.ts_.transform(mats)

    def _epoch_cache_path(self, epoch: np.ndarray) -> Optional[Path]:
        if not self.use_cache or not self.cache_dir:
            return None

        epoch = np.asarray(epoch)
        payload = (
            f"shape={epoch.shape}|dtype={epoch.dtype}|nperseg_cap={self.nperseg_cap}|".encode("utf-8")
            + np.ascontiguousarray(epoch).view(np.uint8).tobytes()
        )
        digest = hashlib.sha1(payload).hexdigest()

        cache_root = Path(self.cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        subdir = cache_root / digest[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        return subdir / f"{digest}.npy"

    def _compute_single_epoch_mat(self, epoch: np.ndarray) -> np.ndarray:
        epoch = np.asarray(epoch)
        n_channels, n_times = epoch.shape
        mat = np.eye(n_channels, dtype=float)
        nperseg = min(self.nperseg_cap, n_times)

        for i in range(n_channels):
            for j in range(i + 1, n_channels):
                try:
                    _, cxy = coherence(
                        epoch[i],
                        epoch[j],
                        nperseg=nperseg,
                    )
                    v = float(np.nanmean(np.real(cxy)))
                    if not np.isfinite(v):
                        v = 0.0
                except Exception:
                    v = 0.0

                # sécurité numérique
                v = max(min(v, 1.0), -1.0)

                mat[i, j] = v
                mat[j, i] = v

        # symétrisation explicite
        mat = 0.5 * (mat + mat.T)

        # petite régularisation diagonale
        mat += np.eye(n_channels) * 1e-3

        # projection SPD explicite
        eigvals, eigvecs = np.linalg.eigh(mat)
        eigvals = np.clip(eigvals, 1e-6, None)
        mat = eigvecs @ np.diag(eigvals) @ eigvecs.T

        # resymétrisation finale
        mat = 0.5 * (mat + mat.T)

        return mat

    def _coherence_mats(self, X):
        X = np.asarray(X)
        n_epochs, n_channels, _ = X.shape
        mats = np.zeros((n_epochs, n_channels, n_channels), dtype=float)

        hits = 0
        misses = 0

        for e in range(n_epochs):
            epoch = X[e]
            cache_path = self._epoch_cache_path(epoch)

            if cache_path is not None and cache_path.exists():
                try:
                    mats[e] = np.load(cache_path)
                    hits += 1
                    continue
                except Exception:
                    pass

            mats[e] = self._compute_single_epoch_mat(epoch)
            misses += 1

            if cache_path is not None:
                tmp_path = cache_path.with_suffix(".tmp.npy")
                np.save(tmp_path, mats[e])
                os.replace(tmp_path, cache_path)

            if self.verbose >= 2 and ((e + 1) % 10 == 0 or (e + 1) == n_epochs):
                print(
                    f"[coherence] processed {e + 1}/{n_epochs} epochs "
                    f"(hits={hits}, misses={misses})"
                )

        if self.verbose >= 1:
            print(
                f"[coherence] batch done: n_epochs={n_epochs}, hits={hits}, misses={misses}, "
                f"cache_dir={self.cache_dir}"
            )

        return mats


# -----------------------------
# Pipeline registry
# -----------------------------

@dataclass
class PipelineSpec:
    pipeline_id: str
    feature_name: str
    feature_family: str
    scaler_name: str
    classifier_name: str
    classifier_family: str
    band_label: str
    fmin: float
    fmax: float
    csp_components: Optional[int]
    expected_feature_dim: Optional[int]
    estimator: object


def build_scalers(preset: str) -> Dict[str, object]:
    base = {
        "none": "passthrough",
        "SS": StandardScaler(),
        "RS": RobustScaler(),
        "MM": MinMaxScaler(),
        "MA": MaxAbsScaler(),
        "L2": Normalizer(norm="l2"),
        "YJ": PowerTransformer(method="yeo-johnson"),
        "QN": QuantileTransformer(output_distribution="normal", random_state=42),
        "QU": QuantileTransformer(output_distribution="uniform", random_state=42),
    }
    if preset == "focused":
        keep = ["SS", "RS", "none"]
    elif preset == "legacy":
        keep = ["MM", "L2", "SS", "RS"]
    elif preset == "full":
        keep = list(base.keys())
    else:
        raise ValueError(f"Unknown scaler preset: {preset}")
    return {k: base[k] for k in keep}


def build_classifiers(preset: str) -> Dict[str, Tuple[str, object]]:
    classifiers: Dict[str, Tuple[str, object]] = {
        "LR_EN": (
            "linear",
            LogisticRegression(
                penalty="elasticnet",
                l1_ratio=0.5,
                solver="saga",
                max_iter=3000,
                random_state=42,
            ),
        ),
        "RF": (
            "ensemble",
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        "L-SVM": (
            "svm",
            SVC(kernel="linear", probability=True, random_state=42),
        ),
        "RBF-SVM": (
            "svm",
            SVC(kernel="rbf", probability=True, random_state=42),
        ),
        "LDA": (
            "linear",
            LinearDiscriminantAnalysis(),
        ),
    }

    mlps = {
        "MLP_1": MLPClassifier(hidden_layer_sizes=(20,), activation="relu", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_2": MLPClassifier(hidden_layer_sizes=(50,), activation="relu", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_3": MLPClassifier(hidden_layer_sizes=(100,), activation="relu", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_4": MLPClassifier(hidden_layer_sizes=(20,), activation="logistic", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_5": MLPClassifier(hidden_layer_sizes=(50,), activation="logistic", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_6": MLPClassifier(hidden_layer_sizes=(10, 30, 10), activation="relu", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_7": MLPClassifier(hidden_layer_sizes=(30, 10), activation="relu", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_8": MLPClassifier(hidden_layer_sizes=(50, 20), activation="relu", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_9": MLPClassifier(hidden_layer_sizes=(20,), activation="relu", solver="sgd", learning_rate="constant", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_10": MLPClassifier(hidden_layer_sizes=(50,), activation="relu", solver="sgd", learning_rate="constant", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_11": MLPClassifier(hidden_layer_sizes=(100,), activation="relu", solver="sgd", learning_rate="constant", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_12": MLPClassifier(hidden_layer_sizes=(20,), activation="logistic", solver="sgd", learning_rate="constant", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_13": MLPClassifier(hidden_layer_sizes=(50,), activation="logistic", solver="sgd", learning_rate="constant", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_14": MLPClassifier(hidden_layer_sizes=(20,), activation="relu", solver="adam", alpha=1e-3, max_iter=500, random_state=42),
        "MLP_15": MLPClassifier(hidden_layer_sizes=(50,), activation="relu", solver="adam", alpha=1e-3, max_iter=500, random_state=42),
        "MLP_16": MLPClassifier(hidden_layer_sizes=(20, 20), activation="relu", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
        "MLP_17": MLPClassifier(hidden_layer_sizes=(50, 50), activation="relu", solver="adam", alpha=1e-4, max_iter=500, random_state=42),
    }

    if preset in {"full", "mlp_full"}:
        for k, v in mlps.items():
            classifiers[k] = ("mlp", v)
    elif preset == "paper_core":
        pass
    else:
        raise ValueError(f"Unknown classifier preset: {preset}")

    return classifiers


def build_feature_factories(
    feature_preset: str,
    csp_dims: Sequence[int],
    coherence_cache_dir: Optional[str] = None,
    coherence_verbose: int = 0,
):
    nonlinear_funcs = {
        "hfd": [("hfd", _hfd)],
        "hjorth": [("hj_mob", _hjorth_mobility), ("hj_comp", _hjorth_complexity)],
        "svd_entropy": [("svd_entropy", _svd_entropy)],
        "hurst": [("hurst", _hurst_rs)],
    }

    features = {}
    if feature_preset in {"core", "full"}:
        for n_comp in csp_dims:
            features[f"csp_{n_comp}"] = {
                "family": "csp",
                "builder": lambda n=n_comp: CSP(
                    n_components=n,
                    log=True,
                    norm_trace=False,
                ),
                "csp_components": int(n_comp),
            }

        features["cov_tgsp"] = {
            "family": "cov_tgsp",

            "builder": lambda: Pipeline([
                ("cov", Covariances(estimator="oas")),
                ("ts", TangentSpace()),
            ]),
            "csp_components": None,
        }

        features["con_instantaneous+tgsp"] = {
            "family": "connectivity_tgsp",
            "builder": lambda cache_dir=coherence_cache_dir, verbose=coherence_verbose: InstantaneousCoherenceTangentSpace(
                cache_dir=cache_dir,
                verbose=verbose,
            ),
            "csp_components": None,
        }

        for name, funcs in nonlinear_funcs.items():
            if feature_preset == "core" and name not in {"hfd", "hjorth", "svd_entropy"}:
                continue
            features[name] = {
                "family": "nonlinear",
                "builder": lambda f=funcs: ChannelwiseFunctionFeatures(f),
                "csp_components": None,
            }
    else:
        raise ValueError(f"Unknown feature preset: {feature_preset}")

    return features


def infer_expected_dim(
    feature_name: str,
    n_channels: int,
    csp_components: Optional[int],
) -> Optional[int]:
    if feature_name.startswith("csp_"):
        return csp_components
    if feature_name == "cov_tgsp":
        return int(n_channels * (n_channels + 1) / 2)
    if feature_name == "con_instantaneous+tgsp":
        return int(n_channels * (n_channels + 1) / 2)
    if feature_name in {"hfd", "svd_entropy", "hurst"}:
        return n_channels
    if feature_name == "hjorth":
        return 2 * n_channels
    return None


def build_pipeline_specs(
    bands: Sequence[Tuple[str, float, float]],
    scalers: Dict[str, object],
    classifiers: Dict[str, Tuple[str, object]],
    feature_preset: str,
    csp_dims: Sequence[int],
    n_channels: int,
    coherence_cache_dir: Optional[str] = None,
    coherence_verbose: int = 0,
) -> List[PipelineSpec]:
    feature_defs = build_feature_factories(
        feature_preset,
        csp_dims,
        coherence_cache_dir=coherence_cache_dir,
        coherence_verbose=coherence_verbose,
    )
    specs: List[PipelineSpec] = []

    for band_label, fmin, fmax in bands:
        for feat_name, feat_def in feature_defs.items():
            for scaler_name, scaler in scalers.items():
                for clf_name, (clf_family, clf_estimator) in classifiers.items():
                    pipe_id = f"{band_label}__{feat_name}__{scaler_name}__{clf_name}"

                    feat_transformer = feat_def["builder"]()
                    steps = [("features", feat_transformer)]
                    if scaler != "passthrough":
                        steps.append(("scaler", clone(scaler)))
                    steps.append(("clf", clone(clf_estimator)))
                    estimator = Pipeline(steps)

                    expected_dim = infer_expected_dim(
                        feat_name,
                        n_channels,
                        feat_def["csp_components"],
                    )

                    specs.append(
                        PipelineSpec(
                            pipeline_id=pipe_id,
                            feature_name=feat_name,
                            feature_family=feat_def["family"],
                            scaler_name=scaler_name,
                            classifier_name=clf_name,
                            classifier_family=clf_family,
                            band_label=band_label,
                            fmin=fmin,
                            fmax=fmax,
                            csp_components=feat_def["csp_components"],
                            expected_feature_dim=expected_dim,
                            estimator=estimator,
                        )
                    )

    return specs


# -----------------------------
# IO helpers
# -----------------------------

def ensure_dirs(root: Path):
    (root / "chunks").mkdir(parents=True, exist_ok=True)
    (root / "snapshots").mkdir(parents=True, exist_ok=True)
    (root / "moabb_hdf5").mkdir(parents=True, exist_ok=True)
    (root / "coherence_cache").mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, indent=2, default=str))


def append_csv(df: pd.DataFrame, path: Path):
    exists = path.exists()
    df.to_csv(path, mode="a", index=False, header=not exists)


def update_progress(path: Path, done_chunk_ids: List[int], failed_chunk_ids: List[int]):
    write_json(
        path,
        {
            "done_chunk_ids": done_chunk_ids,
            "failed_chunk_ids": failed_chunk_ids,
            "updated_at": time.time(),
        },
    )


def merge_metric_frames(metric_frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    merged = None
    stable_keys_priority = [
        "dataset",
        "subject",
        "session",
        "run",
        "channels",
        "n_sessions",
        "samples",
        "pipeline",
        "pipeline_id",
    ]

    for metric, df in metric_frames.items():
        tmp = df.copy()

        if "score" in tmp.columns:
            tmp = tmp.rename(columns={"score": metric})

        key_cols = [c for c in stable_keys_priority if c in tmp.columns]
        keep_cols = key_cols + [metric]
        tmp = tmp[keep_cols].copy()
        tmp = tmp.groupby(key_cols, dropna=False, as_index=False).first()

        if merged is None:
            merged = tmp
        else:
            merged = merged.merge(tmp, on=key_cols, how="outer")

    return merged if merged is not None else pd.DataFrame()


def normalize_result_frame(
    df: pd.DataFrame,
    specs_lookup: Dict[str, PipelineSpec],
    dataset_name: str,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if "pipeline" not in out.columns and "pipeline_id" in out.columns:
        out["pipeline"] = out["pipeline_id"]
    if "pipeline_id" not in out.columns and "pipeline" in out.columns:
        out["pipeline_id"] = out["pipeline"]

    out["dataset"] = out.get("dataset", dataset_name)

    meta_rows = []
    for pid in out["pipeline_id"].astype(str).tolist():
        spec = specs_lookup[pid]
        meta_rows.append(
            {
                "pipeline_id": spec.pipeline_id,
                "feature_name": spec.feature_name,
                "feature_family": spec.feature_family,
                "scaler_name": spec.scaler_name,
                "classifier_name": spec.classifier_name,
                "classifier_family": spec.classifier_family,
                "band_label": spec.band_label,
                "fmin": spec.fmin,
                "fmax": spec.fmax,
                "csp_components": spec.csp_components,
                "expected_feature_dim": spec.expected_feature_dim,
            }
        )

    meta = pd.DataFrame(meta_rows)
    out = pd.concat(
        [out.reset_index(drop=True), meta.drop(columns=["pipeline_id"]).reset_index(drop=True)],
        axis=1,
    )
    return out


def build_clean_wide_results(raw_csv: Path, out_csv: Path):
    if not raw_csv.exists():
        return

    df = pd.read_csv(raw_csv)

    metric_cols = [
        c for c in [
            "accuracy",
            "balanced_accuracy",
            "roc_auc",
            "f1",
            "precision",
            "recall",
            "score",
        ] if c in df.columns
    ]

    stable_cols = [
        c for c in [
            "dataset",
            "subject",
            "session",
            "run",
            "channels",
            "n_sessions",
            "samples",
            "pipeline",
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
        ] if c in df.columns
    ]

    if not metric_cols or not stable_cols:
        return

    agg_dict = {m: "max" for m in metric_cols}
    clean_df = df.groupby(stable_cols, dropna=False, as_index=False).agg(agg_dict)
    clean_df.to_csv(out_csv, index=False)


def summarize_raw(clean_csv: Path, out_csv: Path):
    if not clean_csv.exists():
        return

    df = pd.read_csv(clean_csv)

    metric_cols = [
        c for c in [
            "accuracy",
            "balanced_accuracy",
            "roc_auc",
            "f1",
            "precision",
            "recall",
            "score",
        ] if c in df.columns
    ]

    group_cols = [
        c for c in [
            "dataset",
            "pipeline",
            "pipeline_id",
            "feature_name",
            "feature_family",
            "scaler_name",
            "classifier_name",
            "classifier_family",
            "band_label",
            "fmin",
            "fmax",
            "expected_feature_dim",
        ] if c in df.columns
    ]

    if not metric_cols or not group_cols:
        return

    agg = df.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std", "median"])
    agg.columns = ["_".join(col).strip("_") for col in agg.columns.to_flat_index()]
    agg = agg.reset_index()
    agg.to_csv(out_csv, index=False)


# -----------------------------
# MOABB execution helpers
# -----------------------------

def build_paradigm(fmin: float, fmax: float):
    return LeftRightImagery(fmin=fmin, fmax=fmax, tmin=0.6, tmax=2.0)


def run_evaluation_single_metric(
    dataset,
    paradigm,
    pipelines,
    metric,
    overwrite: bool = False,
    hdf5_path: Optional[str] = None,
) -> pd.DataFrame:
    try:
        paradigm.scoring = metric
    except Exception:
        pass

    evaluation = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        suffix=f"_{metric}",
        overwrite=overwrite,
        n_jobs=1,
        hdf5_path=hdf5_path,
    )
    return evaluation.process(pipelines)


# -----------------------------
# Main
# -----------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=str, default="results_zhou_revised")
    ap.add_argument("--bands", nargs="*", default=["8-15", "8-30"])
    ap.add_argument("--feature-preset", choices=["core", "full"], default="core")
    ap.add_argument("--classifier-preset", choices=["paper_core", "full"], default="full")
    ap.add_argument("--scaler-preset", choices=["focused", "legacy", "full"], default="legacy")
    ap.add_argument(
        "--metrics",
        nargs="*",
        default=["accuracy", "balanced_accuracy", "roc_auc", "f1", "precision", "recall"],
    )
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--csp-dims", nargs="*", type=int, default=[2])
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--start-chunk", type=int, default=1)
    ap.add_argument("--end-chunk", type=int, default=None)
    ap.add_argument("--coherence-cache-dir", type=str, default=None)
    ap.add_argument("--coherence-verbose", type=int, default=0)
    return ap.parse_args()


def parse_bands(labels: Sequence[str]) -> List[Tuple[str, float, float]]:
    mapping = {
        "8-15": ("8-15", 8.0, 15.0),
        "8-30": ("8-30", 8.0, 30.0),
    }
    out = []
    for lab in labels:
        if lab not in mapping:
            raise ValueError(f"Unsupported band label: {lab}")
        out.append(mapping[lab])
    return out


def chunked(items: Sequence, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    ensure_dirs(outdir)

    moabb_hdf5_dir = outdir / "moabb_hdf5"
    moabb_hdf5_dir.mkdir(parents=True, exist_ok=True)

    coherence_cache_dir = args.coherence_cache_dir
    if coherence_cache_dir is None:
        coherence_cache_dir = str(outdir / "coherence_cache")
    Path(coherence_cache_dir).mkdir(parents=True, exist_ok=True)

    dataset = Zhou2016()
    if args.max_subjects is not None:
        dataset.subject_list = dataset.subject_list[: args.max_subjects]

    dataset_name = dataset.code if hasattr(dataset, "code") else "Zhou2016"
    n_channels = 14

    bands = parse_bands(args.bands)
    scalers = build_scalers(args.scaler_preset)
    classifiers = build_classifiers(args.classifier_preset)
    specs = build_pipeline_specs(
        bands,
        scalers,
        classifiers,
        args.feature_preset,
        args.csp_dims,
        n_channels=n_channels,
        coherence_cache_dir=coherence_cache_dir,
        coherence_verbose=args.coherence_verbose,
    )
    specs_lookup = {s.pipeline_id: s for s in specs}

    registry_df = pd.DataFrame(
        [{k: v for k, v in asdict(s).items() if k != "estimator"} for s in specs]
    )
    registry_df.to_csv(outdir / "pipeline_registry_all.csv", index=False)

    manifest = {
        "dataset": dataset_name,
        "subject_count": len(dataset.subject_list),
        "bands": bands,
        "feature_preset": args.feature_preset,
        "classifier_preset": args.classifier_preset,
        "scaler_preset": args.scaler_preset,
        "metrics": args.metrics,
        "chunk_size": args.chunk_size,
        "csp_dims": args.csp_dims,
        "pipeline_count": len(specs),
        "coherence_cache_dir": coherence_cache_dir,
        "coherence_verbose": args.coherence_verbose,
        "created_at": time.time(),
    }
    write_json(outdir / "run_manifest.json", manifest)

    chunks = list(chunked(specs, args.chunk_size))
    n_chunks = len(chunks)

    if args.start_chunk < 1:
        raise ValueError(f"--start-chunk must be >= 1, got {args.start_chunk}")

    if args.end_chunk is not None and args.end_chunk < args.start_chunk:
        raise ValueError(
            f"--end-chunk ({args.end_chunk}) must be >= --start-chunk ({args.start_chunk})"
        )

    if args.start_chunk > n_chunks:
        raise ValueError(
            f"--start-chunk ({args.start_chunk}) is > total number of chunks ({n_chunks})"
        )

    if args.end_chunk is not None and args.end_chunk > n_chunks:
        raise ValueError(
            f"--end-chunk ({args.end_chunk}) is > total number of chunks ({n_chunks})"
        )

    write_json(
        outdir / "chunk_plan.json",
        {"n_chunks": len(chunks), "chunk_sizes": [len(c) for c in chunks]},
    )

    progress_path = outdir / "progress.json"
    done_chunk_ids, failed_chunk_ids = [], []

    if args.resume and progress_path.exists():
        prev = json.loads(progress_path.read_text())
        done_chunk_ids = list(prev.get("done_chunk_ids", []))
        failed_chunk_ids = list(prev.get("failed_chunk_ids", []))

    raw_csv = outdir / "raw_subject_level_results.csv"

    for chunk_id, chunk_specs in enumerate(chunks, start=1):
        if chunk_id < args.start_chunk:
            continue

        if args.end_chunk is not None and chunk_id > args.end_chunk:
            break

        if chunk_id in done_chunk_ids:
            print(f"[resume] skipping completed chunk {chunk_id}/{len(chunks)}")
            continue

        print(f"[run] chunk {chunk_id}/{len(chunks)} with {len(chunk_specs)} pipelines")
        t0 = time.time()

        try:
            per_band_groups: Dict[str, List[PipelineSpec]] = {}
            for spec in chunk_specs:
                per_band_groups.setdefault(spec.band_label, []).append(spec)

            chunk_frames = []
            for _, group_specs in per_band_groups.items():
                pipelines = {s.pipeline_id: s.estimator for s in group_specs}

                metric_frames = {}
                for metric in args.metrics:
                    print(f"  - metric: {metric}")
                    paradigm = build_paradigm(group_specs[0].fmin, group_specs[0].fmax)
                    metric_frames[metric] = run_evaluation_single_metric(
                        dataset,
                        paradigm,
                        pipelines,
                        metric,
                        overwrite=args.overwrite,
                        hdf5_path=str(moabb_hdf5_dir),
                    )

                merged = merge_metric_frames(metric_frames)
                res = normalize_result_frame(merged, specs_lookup, dataset_name)

                if not res.empty:
                    chunk_frames.append(res)

            if chunk_frames:
                chunk_df = pd.concat(chunk_frames, ignore_index=True)
                chunk_path = outdir / "chunks" / f"chunk_{chunk_id:04d}.csv"
                chunk_df.to_csv(chunk_path, index=False)
                append_csv(chunk_df, raw_csv)
                build_clean_wide_results(raw_csv, outdir / "raw_subject_level_results_clean.csv")
                summarize_raw(
                    outdir / "raw_subject_level_results_clean.csv",
                    outdir / "snapshots" / "summary_snapshot.csv",
                )
                done_chunk_ids.append(chunk_id)
                if chunk_id in failed_chunk_ids:
                    failed_chunk_ids.remove(chunk_id)
            else:
                failed_chunk_ids.append(chunk_id)

            update_progress(progress_path, done_chunk_ids, failed_chunk_ids)
            print(f"[done] chunk {chunk_id}/{len(chunks)} in {time.time() - t0:.1f}s")

        except Exception as exc:
            print(f"[error] chunk {chunk_id} failed: {exc}", file=sys.stderr)
            if chunk_id not in failed_chunk_ids:
                failed_chunk_ids.append(chunk_id)
            update_progress(progress_path, done_chunk_ids, failed_chunk_ids)
            if not args.resume:
                raise

    build_clean_wide_results(raw_csv, outdir / "raw_subject_level_results_clean.csv")
    summarize_raw(
        outdir / "raw_subject_level_results_clean.csv",
        outdir / "summary_final.csv",
    )
    print("[complete] benchmark finished")


if __name__ == "__main__":
    main()