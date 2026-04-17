from __future__ import annotations

import numpy as np
from scipy.signal import coherence, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

from .utils import summarize_series


MOTOR_LEFT = ["C3", "CP3", "FC3"]
MOTOR_RIGHT = ["C4", "CP4", "FC4"]
MIDLINE = ["CZ", "CPZ", "FCZ"]


def _bandpower_from_psd(freqs, psd, fmin, fmax):
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return np.zeros(psd.shape[:-1], dtype=float)

    integrator = getattr(np, "trapezoid", None)
    if integrator is None:
        integrator = np.trapz

    return integrator(psd[..., mask], freqs[mask], axis=-1)


def _cov_eig_summaries(X: np.ndarray) -> dict[str, float]:
    eigvals = []
    conds = []
    traces = []
    offdiag_means = []
    for trial in X:
        cov = np.cov(trial)
        vals = np.linalg.eigvalsh(cov)
        eigvals.append(vals)
        traces.append(float(np.trace(cov)))
        conds.append(float(np.max(vals) / max(np.min(vals), 1e-12)))
        off = cov.copy()
        np.fill_diagonal(off, 0.0)
        offdiag_means.append(float(np.mean(np.abs(off))))
    eigvals = np.asarray(eigvals, dtype=float)
    out = summarize_series(eigvals.reshape(-1), "cov_eig")
    out.update(summarize_series(np.asarray(conds, dtype=float), "cov_cond"))
    out.update(summarize_series(np.asarray(traces, dtype=float), "cov_trace"))
    out.update(summarize_series(np.asarray(offdiag_means, dtype=float), "cov_offdiag_abs"))
    return out


def _covariance_class_distance(X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    classes = np.unique(y)
    if len(classes) < 2:
        return {"cov_class_frobenius": 0.0, "cov_class_cosine": 0.0}
    covs = []
    for c in classes[:2]:
        Xi = X[y == c]
        if len(Xi) == 0:
            covs.append(None)
            continue
        covs.append(np.mean([np.cov(trial) for trial in Xi], axis=0))
    if any(c is None for c in covs):
        return {"cov_class_frobenius": 0.0, "cov_class_cosine": 0.0}
    a, b = covs
    diff = a - b
    fro = float(np.linalg.norm(diff, ord="fro"))
    avec = a.reshape(-1)
    bvec = b.reshape(-1)
    denom = max(np.linalg.norm(avec) * np.linalg.norm(bvec), 1e-12)
    cos = float(np.dot(avec, bvec) / denom)
    return {"cov_class_frobenius": fro, "cov_class_cosine": cos}


def _trial_energy(X: np.ndarray) -> np.ndarray:
    return np.mean(X ** 2, axis=(1, 2))


def _trial_stability(X: np.ndarray) -> dict[str, float]:
    flattened = X.reshape(X.shape[0], -1)
    if flattened.shape[0] < 2:
        return {"trial_corr__mean": 0.0, "trial_corr__std": 0.0}
    corr = np.corrcoef(flattened)
    iu = np.triu_indices_from(corr, k=1)
    vals = corr[iu]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"trial_corr__mean": 0.0, "trial_corr__std": 0.0}
    return {
        "trial_corr__mean": float(np.mean(vals)),
        "trial_corr__std": float(np.std(vals)),
    }


def _channel_index_map(ch_names: list[str]) -> dict[str, int]:
    return {str(name).upper(): i for i, name in enumerate(ch_names)}


def _region_power_contrasts(mu_band: np.ndarray, beta_band: np.ndarray, ch_names: list[str]) -> dict[str, float]:
    idx = _channel_index_map(ch_names)
    left_idx = [idx[c] for c in MOTOR_LEFT if c in idx]
    right_idx = [idx[c] for c in MOTOR_RIGHT if c in idx]
    mid_idx = [idx[c] for c in MIDLINE if c in idx]

    def _mean_or_zero(arr: np.ndarray, indices: list[int]) -> float:
        if not indices:
            return 0.0
        return float(np.mean(arr[:, indices]))

    left_mu = _mean_or_zero(mu_band, left_idx)
    right_mu = _mean_or_zero(mu_band, right_idx)
    mid_mu = _mean_or_zero(mu_band, mid_idx)
    left_beta = _mean_or_zero(beta_band, left_idx)
    right_beta = _mean_or_zero(beta_band, right_idx)
    mid_beta = _mean_or_zero(beta_band, mid_idx)

    return {
        "mu_motor_left_mean": left_mu,
        "mu_motor_right_mean": right_mu,
        "mu_midline_mean": mid_mu,
        "beta_motor_left_mean": left_beta,
        "beta_motor_right_mean": right_beta,
        "beta_midline_mean": mid_beta,
        "mu_lr_ratio": float((left_mu + 1e-12) / (right_mu + 1e-12)),
        "beta_lr_ratio": float((left_beta + 1e-12) / (right_beta + 1e-12)),
    }


def _hemispheric_asymmetry(mu_band: np.ndarray, beta_band: np.ndarray, ch_names: list[str]) -> dict[str, float]:
    idx = _channel_index_map(ch_names)
    left_idx = [idx[c] for c in MOTOR_LEFT if c in idx]
    right_idx = [idx[c] for c in MOTOR_RIGHT if c in idx]

    def _safe_asym(power: np.ndarray) -> float:
        if not left_idx or not right_idx:
            return 0.0
        left = np.mean(power[:, left_idx])
        right = np.mean(power[:, right_idx])
        return float((left - right) / max(abs(left) + abs(right), 1e-12))

    return {
        "mu_motor_asymmetry": _safe_asym(mu_band),
        "beta_motor_asymmetry": _safe_asym(beta_band),
    }


def _class_balance(y: np.ndarray) -> dict[str, float]:
    y = np.asarray(y)
    if y.size == 0:
        return {"n_trials": 0.0, "class_balance": 0.0, "n_classes": 0.0}
    _, counts = np.unique(y, return_counts=True)
    return {
        "n_trials": float(y.size),
        "class_balance": float(np.min(counts) / np.max(counts)),
        "n_classes": float(len(counts)),
    }


def _trialwise_mu_beta(X: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    freqs, psd = welch(X, fs=sfreq, axis=-1, nperseg=min(X.shape[-1], 256))
    mu_band = _bandpower_from_psd(freqs, psd, 8.0, 15.0)
    beta_band = _bandpower_from_psd(freqs, psd, 15.0, 30.0)
    return mu_band, beta_band


def _trialwise_bands(X: np.ndarray, sfreq: float) -> dict[str, np.ndarray]:
    freqs, psd = welch(X, fs=sfreq, axis=-1, nperseg=min(X.shape[-1], 256))
    return {
        "theta": _bandpower_from_psd(freqs, psd, 4.0, 8.0),
        "mu": _bandpower_from_psd(freqs, psd, 8.0, 15.0),
        "beta": _bandpower_from_psd(freqs, psd, 15.0, 30.0),
        "broad": _bandpower_from_psd(freqs, psd, 4.0, 30.0),
    }


def _simple_class_separability(X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    Xf = X.reshape(X.shape[0], -1)
    y = np.asarray(y)
    if Xf.shape[0] < 4 or len(np.unique(y)) < 2:
        return {"lda_train_acc_proxy": 0.0, "logreg_train_acc_proxy": 0.0}
    out = {"lda_train_acc_proxy": 0.0, "logreg_train_acc_proxy": 0.0}
    try:
        clf = LinearDiscriminantAnalysis()
        clf.fit(Xf, y)
        pred = clf.predict(Xf)
        out["lda_train_acc_proxy"] = float(np.mean(pred == y))
    except Exception:
        pass
    try:
        clf = LogisticRegression(max_iter=500)
        clf.fit(Xf, y)
        pred = clf.predict(Xf)
        out["logreg_train_acc_proxy"] = float(np.mean(pred == y))
    except Exception:
        pass
    return out


def _fisher_ratio_proxy(X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) < 2:
        return {"fisher_ratio_mean": 0.0, "fisher_ratio_max": 0.0}
    Xc = X.mean(axis=-1)
    a = Xc[y == classes[0]]
    b = Xc[y == classes[1]]
    if len(a) == 0 or len(b) == 0:
        return {"fisher_ratio_mean": 0.0, "fisher_ratio_max": 0.0}
    num = (a.mean(axis=0) - b.mean(axis=0)) ** 2
    den = a.var(axis=0) + b.var(axis=0) + 1e-12
    fr = num / den
    return {"fisher_ratio_mean": float(np.mean(fr)), "fisher_ratio_max": float(np.max(fr))}


def _mean_connectivity_summary(X: np.ndarray, y: np.ndarray | None = None) -> dict[str, float]:
    if X.shape[1] < 2:
        return {"coh_mean__mean": 0.0, "coh_mean__std": 0.0, "coh_class_gap": 0.0}
    vals = []
    by_class = {}
    n_trials, n_channels, n_times = X.shape
    nperseg = min(128, n_times)
    max_pairs = min(6, n_channels - 1)
    pairs = [(i, i + 1) for i in range(max_pairs)]
    for ti, trial in enumerate(X):
        trial_vals = []
        for i, j in pairs:
            try:
                _, cxy = coherence(trial[i], trial[j], nperseg=nperseg)
                trial_vals.append(float(np.nanmean(cxy)))
            except Exception:
                continue
        if trial_vals:
            trial_mean = float(np.mean(trial_vals))
            vals.append(trial_mean)
            if y is not None and ti < len(y):
                by_class.setdefault(y[ti], []).append(trial_mean)
    out = summarize_series(np.asarray(vals, dtype=float), "coh_mean")
    if len(by_class) >= 2:
        keys = list(by_class)[:2]
        out["coh_class_gap"] = float(abs(np.mean(by_class[keys[0]]) - np.mean(by_class[keys[1]])))
    else:
        out["coh_class_gap"] = 0.0
    return out


def _spectral_entropy_proxy(X: np.ndarray, sfreq: float) -> dict[str, float]:
    freqs, psd = welch(X, fs=sfreq, axis=-1, nperseg=min(X.shape[-1], 256))
    psd = np.maximum(psd, 1e-12)
    psd = psd / np.sum(psd, axis=-1, keepdims=True)
    ent = -np.sum(psd * np.log(psd), axis=-1)
    return summarize_series(ent.reshape(-1), "spectral_entropy")




def _classwise_band_contrasts(X: np.ndarray, y: np.ndarray, sfreq: float) -> dict[str, float]:
    classes = np.unique(y)
    if len(classes) < 2:
        return {
            "mu_class_gap": 0.0,
            "beta_class_gap": 0.0,
            "theta_class_gap": 0.0,
            "broad_class_gap": 0.0,
            "energy_class_gap": 0.0,
        }
    bands = _trialwise_bands(X, sfreq)
    out = {}
    for band_name, arr in bands.items():
        c0 = float(np.mean(arr[y == classes[0]])) if np.any(y == classes[0]) else 0.0
        c1 = float(np.mean(arr[y == classes[1]])) if np.any(y == classes[1]) else 0.0
        out[f"{band_name}_class_gap"] = abs(c0 - c1)
    e = _trial_energy(X)
    c0 = float(np.mean(e[y == classes[0]])) if np.any(y == classes[0]) else 0.0
    c1 = float(np.mean(e[y == classes[1]])) if np.any(y == classes[1]) else 0.0
    out["energy_class_gap"] = abs(c0 - c1)
    return out


def _classwise_region_asymmetry(X: np.ndarray, y: np.ndarray, ch_names: list[str], sfreq: float) -> dict[str, float]:
    classes = np.unique(y)
    if len(classes) < 2:
        return {"mu_motor_asym_gap_by_class": 0.0, "beta_motor_asym_gap_by_class": 0.0}
    bands = _trialwise_bands(X, sfreq)
    mu_band, beta_band = bands["mu"], bands["beta"]
    idx = _channel_index_map(ch_names)
    left_idx = [idx[c] for c in MOTOR_LEFT if c in idx]
    right_idx = [idx[c] for c in MOTOR_RIGHT if c in idx]
    if not left_idx or not right_idx:
        return {"mu_motor_asym_gap_by_class": 0.0, "beta_motor_asym_gap_by_class": 0.0}

    def _asym(arr, mask):
        left = float(np.mean(arr[mask][:, left_idx]))
        right = float(np.mean(arr[mask][:, right_idx]))
        return (left - right) / max(abs(left) + abs(right), 1e-12)

    c0, c1 = classes[:2]
    return {
        "mu_motor_asym_gap_by_class": abs(_asym(mu_band, y == c0) - _asym(mu_band, y == c1)),
        "beta_motor_asym_gap_by_class": abs(_asym(beta_band, y == c0) - _asym(beta_band, y == c1)),
    }


def _classwise_covariance_separation(X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    classes = np.unique(y)
    if len(classes) < 2:
        return {"cov_trace_class_gap": 0.0, "cov_offdiag_class_gap": 0.0}
    cov_stats = []
    for c in classes[:2]:
        Xi = X[y == c]
        if len(Xi) == 0:
            cov_stats.append((0.0, 0.0))
            continue
        cov = np.mean([np.cov(trial) for trial in Xi], axis=0)
        off = cov.copy()
        np.fill_diagonal(off, 0.0)
        cov_stats.append((float(np.trace(cov)), float(np.mean(np.abs(off)))))
    return {
        "cov_trace_class_gap": abs(cov_stats[0][0] - cov_stats[1][0]),
        "cov_offdiag_class_gap": abs(cov_stats[0][1] - cov_stats[1][1]),
    }


def _channel_variance_summary(X: np.ndarray) -> dict[str, float]:
    var_by_channel = np.var(X, axis=(0, 2)) if X.size else np.zeros(1)
    return summarize_series(var_by_channel, "channel_var")


def compute_subject_band_feature_row(
    X: np.ndarray,
    y: np.ndarray,
    ch_names: list[str],
    sfreq: float,
    dataset: str,
    subject: str,
    band_label: str,
    fmin: float,
    fmax: float,
    paradigm_tmin: float,
    paradigm_tmax: float,
) -> dict[str, float | str]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    out: dict[str, float | str] = {
        "dataset": dataset,
        "subject": str(subject),
        "band_label": band_label,
        "fmin": float(fmin),
        "fmax": float(fmax),
        "paradigm_tmin": float(paradigm_tmin),
        "paradigm_tmax": float(paradigm_tmax),
        "sfreq": float(sfreq),
        "n_channels": float(X.shape[1]),
        "trial_length_samples": float(X.shape[2]),
        "trial_length_seconds": float(X.shape[2] / sfreq),
    }

    out.update(_class_balance(y))

    trial_energy = _trial_energy(X)
    out.update(summarize_series(trial_energy, "trial_energy"))

    bands = _trialwise_bands(X, sfreq)
    mu_band = bands["mu"]
    beta_band = bands["beta"]
    theta_band = bands["theta"]
    broad_band = bands["broad"]

    out.update(summarize_series(theta_band.reshape(-1), "theta_power"))
    out.update(summarize_series(mu_band.reshape(-1), "mu_power"))
    out.update(summarize_series(beta_band.reshape(-1), "beta_power"))
    out.update(summarize_series(broad_band.reshape(-1), "broad_power"))

    beta_mu_ratio = beta_band / np.maximum(mu_band, 1e-12)
    theta_mu_ratio = theta_band / np.maximum(mu_band, 1e-12)
    out.update(summarize_series(beta_mu_ratio.reshape(-1), "beta_mu_ratio"))
    out.update(summarize_series(theta_mu_ratio.reshape(-1), "theta_mu_ratio"))
    out.update(_hemispheric_asymmetry(mu_band, beta_band, ch_names))
    out.update(_region_power_contrasts(mu_band, beta_band, ch_names))

    out.update(_cov_eig_summaries(X))
    out.update(_channel_variance_summary(X))
    out.update(_covariance_class_distance(X, y))
    out.update(_classwise_covariance_separation(X, y))
    out.update(_trial_stability(X))
    out.update(_simple_class_separability(X, y))
    out.update(_fisher_ratio_proxy(X, y))
    out.update(_classwise_band_contrasts(X, y, sfreq))
    out.update(_classwise_region_asymmetry(X, y, ch_names, sfreq))
    out.update(_mean_connectivity_summary(X, y))
    out.update(_spectral_entropy_proxy(X, sfreq))

    return out
