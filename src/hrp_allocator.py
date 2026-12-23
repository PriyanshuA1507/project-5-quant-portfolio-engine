from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from src.optimizer import OptimizationResult, _build_result, _validate_bounds


@dataclass(frozen=True)
class MarchenkoPasturResult:
    raw_correlation: pd.DataFrame
    denoised_correlation: pd.DataFrame
    denoised_covariance: pd.DataFrame
    raw_eigenvalues: np.ndarray
    denoised_eigenvalues: np.ndarray
    lambda_plus: float
    lambda_minus: float
    aspect_ratio_q: float
    n_signal_factors: int
    variance_explained_by_signal: float


@dataclass(frozen=True)
class HRPResult:
    portfolio: OptimizationResult
    ordered_tickers: list[str]
    quasi_diagonal_correlation: pd.DataFrame
    linkage_matrix: np.ndarray
    rmt_result: MarchenkoPasturResult | None
    linkage_method: str


def marchenko_pastur_pdf(
    eigenvalue_grid: np.ndarray,
    aspect_ratio_q: float,
    sigma_sq: float = 1.0,
) -> np.ndarray:
    if aspect_ratio_q <= 0.0:
        raise ValueError("aspect_ratio_q must be strictly positive.")
    inv_sqrt_q = np.sqrt(1.0 / aspect_ratio_q)
    lam_min = sigma_sq * (1.0 - inv_sqrt_q) ** 2
    lam_max = sigma_sq * (1.0 + inv_sqrt_q) ** 2
    inside = (eigenvalue_grid >= lam_min) & (eigenvalue_grid <= lam_max) & (eigenvalue_grid > 1e-12)
    pdf = np.zeros_like(eigenvalue_grid, dtype=float)
    x = eigenvalue_grid[inside]
    pdf[inside] = (aspect_ratio_q / (2.0 * np.pi * sigma_sq * x)) * np.sqrt(
        np.maximum((lam_max - x) * (x - lam_min), 0.0)
    )
    return pdf


def denoise_correlation_marchenko_pastur(
    returns: pd.DataFrame,
    trading_days: int = 252,
) -> MarchenkoPasturResult:
    clean = returns.dropna(how="any")
    if clean.shape[0] < 5 or clean.shape[1] < 2:
        raise ValueError("Insufficient return observations for Marchenko-Pastur denoising.")

    tickers = [str(c) for c in clean.columns]
    n_obs, n_assets = clean.shape
    aspect_ratio_q = float(n_obs) / float(n_assets)

    raw_corr_mat = clean.corr().to_numpy(dtype=float)
    raw_corr_mat = 0.5 * (raw_corr_mat + raw_corr_mat.T)
    np.fill_diagonal(raw_corr_mat, 1.0)

    eigvals, eigvecs = np.linalg.eigh(raw_corr_mat)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1e-12)
    eigvecs = eigvecs[:, order]

    inv_sqrt_q = np.sqrt(float(n_assets) / float(n_obs))
    lambda_plus = float((1.0 + inv_sqrt_q) ** 2)
    lambda_minus = float(max(1.0 - inv_sqrt_q, 0.0) ** 2)

    signal_mask = eigvals > lambda_plus
    n_signal = int(np.sum(signal_mask))

    denoised_eigs = eigvals.copy()
    if n_signal < n_assets:
        noise_mean = float(np.mean(eigvals[~signal_mask]))
        denoised_eigs[~signal_mask] = max(noise_mean, 1e-10)

    reconstructed = eigvecs @ np.diag(denoised_eigs) @ eigvecs.T
    reconstructed = 0.5 * (reconstructed + reconstructed.T)
    diag_sqrt = np.sqrt(np.maximum(np.diag(reconstructed), 1e-12))
    denoised_corr_mat = reconstructed / np.outer(diag_sqrt, diag_sqrt)
    denoised_corr_mat = np.clip(denoised_corr_mat, -1.0, 1.0)
    np.fill_diagonal(denoised_corr_mat, 1.0)

    ann_vols = clean.std(ddof=1).to_numpy(dtype=float) * np.sqrt(trading_days)
    denoised_cov_mat = denoised_corr_mat * np.outer(ann_vols, ann_vols)
    denoised_cov_mat = 0.5 * (denoised_cov_mat + denoised_cov_mat.T)
    min_eig = float(np.min(np.linalg.eigvalsh(denoised_cov_mat)))
    if min_eig < 1e-10:
        denoised_cov_mat = denoised_cov_mat + np.eye(n_assets) * (1e-10 - min_eig)

    var_explained = float(np.sum(eigvals[signal_mask]) / np.sum(eigvals)) if n_signal > 0 else 0.0

    return MarchenkoPasturResult(
        raw_correlation=pd.DataFrame(raw_corr_mat, index=tickers, columns=tickers),
        denoised_correlation=pd.DataFrame(denoised_corr_mat, index=tickers, columns=tickers),
        denoised_covariance=pd.DataFrame(denoised_cov_mat, index=tickers, columns=tickers),
        raw_eigenvalues=eigvals,
        denoised_eigenvalues=denoised_eigs,
        lambda_plus=lambda_plus,
        lambda_minus=lambda_minus,
        aspect_ratio_q=aspect_ratio_q,
        n_signal_factors=n_signal,
        variance_explained_by_signal=var_explained,
    )


def _cluster_variance(cov: np.ndarray, cluster_indices: list[int]) -> float:
    sub_cov = cov[np.ix_(cluster_indices, cluster_indices)]
    diag = np.maximum(np.diag(sub_cov), 1e-12)
    ivp = 1.0 / diag
    ivp = ivp / float(np.sum(ivp))
    return float(ivp @ sub_cov @ ivp)


def _recursive_bisection(cov: np.ndarray, sorted_indices: list[int]) -> np.ndarray:
    weights = np.ones(cov.shape[0], dtype=float)
    clusters: list[list[int]] = [sorted_indices]
    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            split = len(cluster) // 2
            left = cluster[:split]
            right = cluster[split:]
            var_left = _cluster_variance(cov, left)
            var_right = _cluster_variance(cov, right)
            denom = var_left + var_right
            alpha = 1.0 - (var_left / denom) if denom > 1e-16 else 0.5
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
    total = float(np.sum(weights))
    return weights / total if total > 1e-12 else np.full(cov.shape[0], 1.0 / cov.shape[0])


def compute_hrp_allocation(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.065,
    min_weight: float = 0.0,
    max_weight: float = 0.25,
    linkage_method: str = "ward",
    use_rmt_denoising: bool = True,
    trading_days: int = 252,
) -> HRPResult:
    clean = returns.dropna(how="any")
    if clean.shape[0] < 5 or clean.shape[1] < 2:
        raise ValueError("At least 2 assets and 5 overlapping days are required for HRP.")

    tickers = [str(c) for c in clean.columns]
    n = len(tickers)
    min_w, max_w = _validate_bounds(n, min_weight, max_weight)

    rmt_res: MarchenkoPasturResult | None = None
    if use_rmt_denoising:
        rmt_res = denoise_correlation_marchenko_pastur(clean, trading_days=trading_days)
        corr_mat = rmt_res.denoised_correlation.to_numpy(dtype=float)
        cov_mat = rmt_res.denoised_covariance.to_numpy(dtype=float)
    else:
        corr_mat = clean.corr().to_numpy(dtype=float)
        corr_mat = 0.5 * (corr_mat + corr_mat.T)
        np.fill_diagonal(corr_mat, 1.0)
        cov_mat = clean.cov(ddof=1).to_numpy(dtype=float) * float(trading_days)
        cov_mat = 0.5 * (cov_mat + cov_mat.T)

    dist_mat = np.sqrt(np.maximum(0.5 * (1.0 - corr_mat), 0.0))
    np.fill_diagonal(dist_mat, 0.0)
    condensed = squareform(dist_mat, checks=False)
    link = linkage(condensed, method=linkage_method)
    ordered_indices = [int(i) for i in leaves_list(link)]
    ordered_tickers = [tickers[i] for i in ordered_indices]

    hrp_weights = _recursive_bisection(cov_mat, ordered_indices)
    mu = clean.mean().to_numpy(dtype=float) * float(trading_days)

    portfolio = _build_result(
        strategy="Hierarchical Risk Parity (HRP)",
        weights_arr=hrp_weights,
        mu=mu,
        cov=cov_mat,
        tickers=tickers,
        risk_free_rate=risk_free_rate,
        min_weight=min_w,
        max_weight=max_w,
        success=True,
        message=f"HRP via {linkage_method} linkage ({'RMT denoised' if use_rmt_denoising else 'raw covariance'}).",
        shrinkage_intensity=0.0,
    )

    quasi_diag_corr = pd.DataFrame(
        corr_mat[np.ix_(ordered_indices, ordered_indices)],
        index=ordered_tickers,
        columns=ordered_tickers,
    )

    return HRPResult(
        portfolio=portfolio,
        ordered_tickers=ordered_tickers,
        quasi_diagonal_correlation=quasi_diag_corr,
        linkage_matrix=link,
        rmt_result=rmt_res,
        linkage_method=linkage_method,
    )
