from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from moabb.paradigms import LeftRightImagery

from .configs.dataset_catalog import DATASET_SPECS
from .eeg_features import compute_subject_band_feature_row
from .utils import ensure_dir, safe_subject

BANDS = {
    "8-15": (8.0, 15.0),
    "8-30": (8.0, 30.0),
}


def _infer_sfreq_and_channels(dataset_obj, subject: int | str) -> tuple[float, list[str]]:
    data = dataset_obj.get_data(subjects=[int(subject)])
    subj_key = int(subject)
    first_session = next(iter(data[subj_key].values()))
    first_run = next(iter(first_session.values()))
    sfreq = float(first_run.info["sfreq"])
    ch_names = list(first_run.info["ch_names"])
    return sfreq, ch_names


def extract_subject_features_for_dataset(
    dataset_name: str,
    subjects: Iterable[str],
    bands: list[str] | None = None,
) -> pd.DataFrame:
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    spec = DATASET_SPECS[dataset_name]
    dataset_obj = spec.moabb_loader()
    bands = bands or ["8-15", "8-30"]

    rows = []
    for subject in subjects:
        if dataset_name == "PhysionetMotorImagery" and str(subject) == "88":
            # Keep behavior explicit; Physionet subject 88 is frequently treated as irregular.
            continue

        sfreq, ch_names = _infer_sfreq_and_channels(dataset_obj, subject)

        for band_label in bands:
            if band_label not in BANDS:
                raise ValueError(f"Unsupported band label: {band_label}")
            fmin, fmax = BANDS[band_label]

            paradigm = LeftRightImagery(fmin=fmin, fmax=fmax, tmin=0.6, tmax=2.0)
            X, y, metadata = paradigm.get_data(dataset=dataset_obj, subjects=[int(subject)])

            row = compute_subject_band_feature_row(
                X=X,
                y=y,
                ch_names=ch_names,
                sfreq=sfreq,
                dataset=dataset_name,
                subject=str(subject),
                band_label=band_label,
                fmin=fmin,
                fmax=fmax,
                paradigm_tmin=0.6,
                paradigm_tmax=2.0,
            )
            row["n_metadata_rows"] = int(len(metadata))
            rows.append(row)

    return pd.DataFrame(rows)


def extract_all_subject_features(
    subject_index_csv: Path,
    outdir: Path,
    datasets: list[str] | None = None,
    bands: list[str] | None = None,
) -> pd.DataFrame:
    ensure_dir(outdir)
    idx = pd.read_csv(subject_index_csv)
    idx["subject"] = idx["subject"].map(safe_subject)

    if datasets:
        idx = idx[idx["dataset"].isin(datasets)].copy()

    frames = []
    for dataset_name, sdf in idx.groupby("dataset"):
        subjects = sdf["subject"].astype(str).tolist()
        frame = extract_subject_features_for_dataset(dataset_name, subjects=subjects, bands=bands)
        if not frame.empty:
            frame.to_csv(outdir / f"subject_features_{dataset_name}.csv", index=False)
            frames.append(frame)

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.to_csv(outdir / "subject_features_all.csv", index=False)
    return out
