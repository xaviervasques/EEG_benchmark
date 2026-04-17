#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from eeg_meta_portfolio.moabb_extract import extract_all_subject_features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects-from", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--bands", nargs="*", default=["8-15", "8-30"])
    args = ap.parse_args()

    extract_all_subject_features(
        subject_index_csv=args.subjects_from,
        outdir=args.outdir,
        datasets=args.datasets,
        bands=args.bands,
    )
    print(f"[done] EEG subject features written to {args.outdir}")


if __name__ == "__main__":
    main()
