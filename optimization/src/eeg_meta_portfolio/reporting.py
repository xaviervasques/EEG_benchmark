from __future__ import annotations

from pathlib import Path
import pandas as pd

from .utils import ensure_dir


def make_summary(selector_summary_csv: Path, portfolio_summary_csv: Path, outdir: Path) -> None:
    ensure_dir(outdir)
    selector = pd.read_csv(selector_summary_csv)
    portfolio = pd.read_csv(portfolio_summary_csv)

    merged = selector.merge(
        portfolio,
        on=["dataset", "k", "search_method"],
        how="left",
        suffixes=("__selector", "__portfolio"),
    )
    merged.to_csv(outdir / "paper_summary.csv", index=False)

    top = merged.sort_values(["dataset", "recommended_score_mean"], ascending=[True, False])
    top.groupby("dataset").head(5).to_csv(outdir / "paper_top_configs.csv", index=False)
