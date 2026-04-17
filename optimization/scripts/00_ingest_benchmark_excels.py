#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from eeg_meta_portfolio.benchmark_io import read_benchmark_excel, save_benchmark_bundle
from eeg_meta_portfolio.utils import ensure_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cho", type=Path, required=False)
    ap.add_argument("--physionet", type=Path, required=False)
    ap.add_argument("--zhou", type=Path, required=False)
    ap.add_argument("--metric", default="balanced_accuracy")
    ap.add_argument("--k-max", type=int, default=10)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    ensure_dir(args.outdir)
    frames = []
    for path in [args.cho, args.physionet, args.zhou]:
        if path is None:
            continue
        frames.append(read_benchmark_excel(path))
    if not frames:
        raise ValueError("Provide at least one benchmark Excel file.")

    df = pd.concat(frames, ignore_index=True)
    save_benchmark_bundle(df, outdir=args.outdir, metric=args.metric, k_max=args.k_max)
    print(f"[done] benchmark bundle written to {args.outdir}")


if __name__ == "__main__":
    main()
