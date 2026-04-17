from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_subject(x) -> str:
    try:
        f = float(x)
        if float(f).is_integer():
            return str(int(f))
    except Exception:
        pass
    return str(x).strip()


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def summarize_series(values: np.ndarray, prefix: str) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            f"{prefix}__mean": 0.0,
            f"{prefix}__std": 0.0,
            f"{prefix}__min": 0.0,
            f"{prefix}__median": 0.0,
            f"{prefix}__max": 0.0,
        }
    return {
        f"{prefix}__mean": float(np.mean(arr)),
        f"{prefix}__std": float(np.std(arr)),
        f"{prefix}__min": float(np.min(arr)),
        f"{prefix}__median": float(np.median(arr)),
        f"{prefix}__max": float(np.max(arr)),
    }


def numeric_frame(df: pd.DataFrame, drop: set[str] | None = None) -> pd.DataFrame:
    drop = drop or set()
    out = df.drop(columns=[c for c in drop if c in df.columns]).copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    keep = [c for c in out.columns if not out[c].isna().all()]
    return out[keep]
