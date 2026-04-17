from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import numpy as np
import pandas as pd


@dataclass
class PortfolioResult:
    selected_pipelines: list[str]
    oracle_in_set: float
    fixed_best_in_set: float
    objective: float
    coverage_gain: float
    redundancy: float
    regret_mean: float
    regret_p90: float


def _safe_corr(a: pd.Series, b: pd.Series) -> float:
    ab = pd.concat([a, b], axis=1).dropna()
    if len(ab) < 3:
        return 0.0
    v = float(ab.iloc[:, 0].corr(ab.iloc[:, 1]))
    return 0.0 if not np.isfinite(v) else float(np.clip(v, -1.0, 1.0))


def _portfolio_stats(
    train_wide: pd.DataFrame,
    candidates: list[str],
    diversity_penalty: float = 0.25,
    regret_weight: float = 0.35,
) -> PortfolioResult:
    sub = train_wide[candidates].copy()
    oracle_per_subject = sub.max(axis=1, skipna=True)
    oracle_in_set = float(oracle_per_subject.mean())
    fixed_best = float(sub.mean(axis=0, skipna=True).max())
    coverage_gain = oracle_in_set - fixed_best

    full_oracle = train_wide.max(axis=1, skipna=True)
    regret = (full_oracle - oracle_per_subject).fillna(0.0).clip(lower=0.0)
    regret_mean = float(regret.mean())
    regret_p90 = float(np.quantile(regret, 0.90)) if len(regret) else 0.0

    redundancy = 0.0
    if len(candidates) > 1:
        vals = []
        for a, b in combinations(candidates, 2):
            vals.append(max(_safe_corr(sub[a], sub[b]), 0.0))
        redundancy = float(np.mean(vals)) if vals else 0.0

    objective = oracle_in_set + 0.75 * coverage_gain - diversity_penalty * redundancy - regret_weight * regret_mean
    return PortfolioResult(
        selected_pipelines=list(candidates),
        oracle_in_set=oracle_in_set,
        fixed_best_in_set=fixed_best,
        objective=objective,
        coverage_gain=coverage_gain,
        redundancy=redundancy,
        regret_mean=regret_mean,
        regret_p90=regret_p90,
    )


def greedy_portfolio(train_wide: pd.DataFrame, k: int, diversity_penalty: float = 0.25, regret_weight: float = 0.35) -> PortfolioResult:
    available = list(train_wide.columns)
    if k >= len(available):
        return _portfolio_stats(train_wide, available, diversity_penalty=diversity_penalty, regret_weight=regret_weight)

    selected: list[str] = []
    while len(selected) < k:
        best_pipe = None
        best_obj = -np.inf
        for pipe in available:
            if pipe in selected:
                continue
            res = _portfolio_stats(train_wide, selected + [pipe], diversity_penalty=diversity_penalty, regret_weight=regret_weight)
            if res.objective > best_obj:
                best_obj = res.objective
                best_pipe = pipe
        assert best_pipe is not None
        selected.append(best_pipe)
    return _portfolio_stats(train_wide, selected, diversity_penalty=diversity_penalty, regret_weight=regret_weight)


def beam_portfolio(train_wide: pd.DataFrame, k: int, beam_width: int = 8, diversity_penalty: float = 0.25, regret_weight: float = 0.35) -> PortfolioResult:
    available = list(train_wide.columns)
    if k >= len(available):
        return _portfolio_stats(train_wide, available, diversity_penalty=diversity_penalty, regret_weight=regret_weight)

    beams: list[list[str]] = [[]]
    for _ in range(k):
        expanded = []
        for base in beams:
            for pipe in available:
                if pipe in base:
                    continue
                expanded.append(sorted(base + [pipe]))
        dedup = []
        seen = set()
        for cand in expanded:
            key = tuple(cand)
            if key not in seen:
                dedup.append(cand)
                seen.add(key)
        beams = sorted(
            dedup,
            key=lambda c: _portfolio_stats(train_wide, c, diversity_penalty=diversity_penalty, regret_weight=regret_weight).objective,
            reverse=True,
        )[:beam_width]
    best = max(beams, key=lambda c: _portfolio_stats(train_wide, c, diversity_penalty=diversity_penalty, regret_weight=regret_weight).objective)
    return _portfolio_stats(train_wide, best, diversity_penalty=diversity_penalty, regret_weight=regret_weight)


def topk_mean_portfolio(train_wide: pd.DataFrame, k: int, diversity_penalty: float = 0.25, regret_weight: float = 0.35) -> PortfolioResult:
    means = train_wide.mean(axis=0, skipna=True).sort_values(ascending=False)
    chosen = means.head(k).index.tolist()
    return _portfolio_stats(train_wide, chosen, diversity_penalty=diversity_penalty, regret_weight=regret_weight)


def greedy_diverse_portfolio(train_wide: pd.DataFrame, k: int, diversity_penalty: float = 0.65, regret_weight: float = 0.35) -> PortfolioResult:
    return greedy_portfolio(train_wide, k=k, diversity_penalty=diversity_penalty, regret_weight=regret_weight)


def regret_greedy_portfolio(train_wide: pd.DataFrame, k: int) -> PortfolioResult:
    # prioritize minimizing regret to the full benchmark oracle
    return greedy_portfolio(train_wide, k=k, diversity_penalty=0.20, regret_weight=0.90)


def submodular_coverage_portfolio(train_wide: pd.DataFrame, k: int, lambda_cov: float = 0.70, lambda_div: float = 0.30) -> PortfolioResult:
    available = list(train_wide.columns)
    full_oracle = train_wide.max(axis=1, skipna=True)
    selected: list[str] = []

    def marginal_score(pipe: str, current: list[str]) -> float:
        cand = current + [pipe]
        sub = train_wide[cand]
        covered = sub.max(axis=1, skipna=True)
        cov_gain = float((covered - (train_wide[current].max(axis=1, skipna=True) if current else 0.0)).fillna(0.0).mean())
        reg = float((full_oracle - covered).fillna(0.0).clip(lower=0.0).mean())
        diversity_bonus = 0.0
        if current:
            sims = [max(_safe_corr(train_wide[pipe], train_wide[p]), 0.0) for p in current]
            diversity_bonus = 1.0 - float(np.mean(sims))
        return lambda_cov * cov_gain + lambda_div * diversity_bonus - 0.25 * reg

    while len(selected) < min(k, len(available)):
        rem = [p for p in available if p not in selected]
        best = max(rem, key=lambda p: marginal_score(p, selected))
        selected.append(best)
    return _portfolio_stats(train_wide, selected, diversity_penalty=0.20, regret_weight=0.50)


def family_constrained_greedy_portfolio(
    train_wide: pd.DataFrame,
    pipeline_to_family: dict[str, str],
    k: int,
    min_unique_families: int = 3,
) -> PortfolioResult:
    available = list(train_wide.columns)
    family_order = []
    for p in available:
        fam = pipeline_to_family.get(p, 'unknown')
        if fam not in family_order:
            family_order.append(fam)
    target_families = family_order[:min(min_unique_families, len(family_order))]

    selected = []
    # seed one per family when possible
    for fam in target_families:
        fam_pipes = [p for p in available if pipeline_to_family.get(p, 'unknown') == fam and p not in selected]
        if not fam_pipes:
            continue
        best = max(fam_pipes, key=lambda p: _portfolio_stats(train_wide, selected + [p], diversity_penalty=0.35, regret_weight=0.45).objective)
        selected.append(best)
        if len(selected) >= k:
            break

    while len(selected) < min(k, len(available)):
        rem = [p for p in available if p not in selected]
        best = max(rem, key=lambda p: _portfolio_stats(train_wide, selected + [p], diversity_penalty=0.35, regret_weight=0.45).objective)
        selected.append(best)
    return _portfolio_stats(train_wide, selected, diversity_penalty=0.35, regret_weight=0.45)
