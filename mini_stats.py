from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

# Optional SciPy import (for exact Student-t CDF). We’ll gracefully fall back if missing.
try:
    from scipy.stats import t as t_dist  # type: ignore
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


# ---------- internal helpers ----------

def _two_sided_p_from_t(tval: float, df: int) -> float:
    """Return two-sided p-value from t-statistic and degrees of freedom.
    Uses SciPy if present; otherwise a normal approximation (fine for df>=30)."""
    if math.isnan(tval) or df < 1:
        return float("nan")
    if _HAVE_SCIPY:
        # exact
        return 2.0 * (1.0 - t_dist.cdf(abs(tval), df=df))
    # fallback: normal approx
    # phi(z) via erf: Phi(z) = 0.5 * (1 + erf(z/sqrt(2)))
    z = abs(tval)
    Phi = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return 2.0 * (1.0 - Phi)


def _pairwise_n(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise sample sizes after dropping NaNs per column pair."""
    cols = df.columns
    N = pd.DataFrame(0, index=cols, columns=cols, dtype=int)
    for i, ci in enumerate(cols):
        col_i = df[ci]
        for j in range(i, len(cols)):
            cj = cols[j]
            col_j = df[cj]
            n = pd.concat([col_i, col_j], axis=1).dropna().shape[0]
            N.loc[ci, cj] = N.loc[cj, ci] = n
    return N


# ---------- public API ----------

def pvals_from_corr(corr: pd.DataFrame, df_for_n: pd.DataFrame) -> pd.DataFrame:
    """Convert a correlation matrix (e.g., df.corr()) into a same-shaped p-value matrix.

    Parameters
    ----------
    corr : pd.DataFrame
        Correlation matrix (columns/rows must be a subset of df_for_n columns, same order).
    df_for_n : pd.DataFrame
        Original DataFrame used to derive pairwise sample sizes (drops NaNs pairwise).

    Returns
    -------
    pd.DataFrame
        Matrix of two-sided p-values testing H0: rho = 0 for each pair.
    """
    cols = corr.columns
    num = df_for_n[cols]  # ensure same order/subset
    N = _pairwise_n(num)

    P = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            if i == j:
                P.iloc[i, j] = 0.0
                continue
            r = corr.iloc[i, j]
            n = int(N.iloc[i, j])
            if n < 3 or np.isnan(r):
                P.iloc[i, j] = np.nan
                continue
            # Guard r==±1 to avoid divide-by-zero (p is effectively 0 if n>=3)
            if abs(r) >= 1.0:
                P.iloc[i, j] = 0.0
                continue
            tval = r * math.sqrt((n - 2) / (1.0 - r * r))
            P.iloc[i, j] = _two_sided_p_from_t(tval, df=n - 2)
    return P


def corr_with_p(
    df: pd.DataFrame,
    *,
    numeric_only: bool = True,
    method: str = "pearson",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute correlation matrix, p-value matrix, and pairwise n directly from a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input frame.
    numeric_only : bool
        If True (default), restrict to numeric columns.
    method : {'pearson','spearman'}
        Correlation method.

    Returns
    -------
    (R, P, N) : tuple of pd.DataFrame
        R = correlations; P = two-sided p-values; N = pairwise sample sizes.
    """
    if numeric_only:
        df_num = df.select_dtypes(include=["number"])
    else:
        df_num = df.copy()

    R = df_num.corr(method=method)
    P = pvals_from_corr(R, df_num)
    N = _pairwise_n(df_num)
    return R, P, N


def corr_vs_target(
    df: pd.DataFrame,
    target: str,
    *,
    method: str = "pearson",
    numeric_only: bool = True,
    dropna_pairwise: bool = True,
) -> pd.DataFrame:
    """One-column convenience: correlation and p-value of each feature vs the target.

    Returns a tidy DataFrame with columns: ['feature','r','p','n'] sorted by |r|.
    """
    if numeric_only:
        df = df.select_dtypes(include=["number"]).join(df[target], how="right")
    cols = [c for c in df.columns if c != target]
    rows = []
    for c in cols:
        pair = df[[target, c]]
        if dropna_pairwise:
            pair = pair.dropna()
        n = pair.shape[0]
        r = pair[target].corr(pair[c], method=method)
        if n < 3 or pd.isna(r):
            rows.append((c, np.nan, np.nan, n))
            continue
        if abs(r) >= 1.0:
            p = 0.0
        else:
            tval = r * math.sqrt((n - 2) / (1.0 - r * r))
            p = _two_sided_p_from_t(tval, df=n - 2)
        rows.append((c, r, p, n))
    out = pd.DataFrame(rows, columns=["feature", "r", "p", "n"])
    out = out.sort_values("r", key=lambda s: s.abs(), ascending=False)
    return out.reset_index(drop=True)


# ---------- time-series helpers (optional but handy) ----------

def difference_numeric(df: pd.DataFrame, order: int = 1, cols: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Return a copy with first (or higher) differences applied to numeric columns (or provided cols)."""
    out = df.copy()
    if cols is None:
        cols = out.select_dtypes(include=["number"]).columns
    for c in cols:
        out[c] = out[c].diff(order)
    return out


def corr_with_p_diffed(
    df: pd.DataFrame,
    *,
    order: int = 1,
    target: Optional[str] = None,
    method: str = "pearson",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Quick, time-series-safer variant: difference numeric columns first, then return (R, P, N).
    If `target` is set, the target itself will also be differenced before correlations."""
    dfd = difference_numeric(df, order=order)
    return corr_with_p(dfd, numeric_only=True, method=method)