"""Claims reserving toolkit: loss triangles, chain-ladder, Bornhuetter-Ferguson,
Mack standard errors, actual-vs-expected monitoring and backtest validation.

Pure pandas/numpy so it runs anywhere (laptop, Databricks notebook, CI).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- triangles
def build_triangle(claims: pd.DataFrame, origin="accident_year", dev="dev_year",
                   value="paid", cumulative=True) -> pd.DataFrame:
    """Turn transaction-level claims (one row per payment) into a loss triangle.

    claims needs an origin period, a development period (1 = first year) and an amount.
    """
    tri = claims.pivot_table(index=origin, columns=dev, values=value, aggfunc="sum")
    tri = tri.sort_index().sort_index(axis=1)
    # mask future cells (calendar period beyond latest diagonal)
    last = tri.index.max()
    for o in tri.index:
        for d in tri.columns:
            if o + d - 1 > last:
                tri.loc[o, d] = np.nan
            elif pd.isna(tri.loc[o, d]):
                tri.loc[o, d] = 0.0
    if cumulative:
        tri = tri.cumsum(axis=1).where(tri.notna())
    return tri


def validate_triangle(tri: pd.DataFrame) -> list[str]:
    """Data-quality checks run before any model fit."""
    issues = []
    if tri.shape[0] != tri.shape[1]:
        issues.append(f"triangle is not square: {tri.shape}")
    for o in tri.index:
        row = tri.loc[o].dropna()
        if (row < 0).any():
            issues.append(f"negative cumulative value in origin {o}")
        if (row.diff().dropna() < -1e-9).any():
            issues.append(f"cumulative paid decreases in origin {o} (check recoveries/reversals)")
    if tri.iloc[:, 0].isna().any():
        issues.append("missing first development period")
    return issues


# ------------------------------------------------------------- chain-ladder
def link_ratios(tri: pd.DataFrame) -> pd.DataFrame:
    cols = list(tri.columns)
    out = {}
    for a, b in zip(cols[:-1], cols[1:]):
        out[f"{a}-{b}"] = tri[b] / tri[a]
    return pd.DataFrame(out)


def ldf_volume_weighted(tri: pd.DataFrame) -> pd.Series:
    cols = list(tri.columns)
    f = {}
    for a, b in zip(cols[:-1], cols[1:]):
        mask = tri[b].notna()
        f[b] = tri.loc[mask, b].sum() / tri.loc[mask, a].sum()
    return pd.Series(f, name="ldf")


def chain_ladder(tri: pd.DataFrame, tail: float = 1.0) -> pd.DataFrame:
    """Return latest, ultimate, IBNR (reserve) and CDF per origin period."""
    f = ldf_volume_weighted(tri)
    cols = list(tri.columns)
    cdf_to_ult = {}
    run = tail
    for d in reversed(cols):
        cdf_to_ult[d] = run
        if d in f.index:
            run *= f[d]
    res = []
    for o in tri.index:
        row = tri.loc[o].dropna()
        d_last = row.index.max()
        latest = row.iloc[-1]
        cdf = cdf_to_ult[d_last]
        res.append({"origin": o, "dev": d_last, "latest": latest, "cdf": cdf,
                    "ultimate": latest * cdf, "ibnr": latest * (cdf - 1)})
    return pd.DataFrame(res).set_index("origin")


def project_full(tri: pd.DataFrame) -> pd.DataFrame:
    """Fill the lower triangle with chain-ladder projections."""
    f = ldf_volume_weighted(tri)
    full = tri.copy()
    cols = list(tri.columns)
    for o in full.index:
        for a, b in zip(cols[:-1], cols[1:]):
            if pd.isna(full.loc[o, b]):
                full.loc[o, b] = full.loc[o, a] * f[b]
    return full


# ------------------------------------------------------ Bornhuetter-Ferguson
def bornhuetter_ferguson(tri: pd.DataFrame, premium: pd.Series, elr: float) -> pd.DataFrame:
    cl = chain_ladder(tri)
    pct_unreported = 1 - 1 / cl["cdf"]
    prior_ult = premium.reindex(cl.index) * elr
    ibnr = prior_ult * pct_unreported
    out = cl[["latest", "cdf"]].copy()
    out["ibnr"] = ibnr
    out["ultimate"] = out["latest"] + ibnr
    return out


# --------------------------------------------------------------- Mack 1993
def mack_se(tri: pd.DataFrame) -> pd.Series:
    """Mack standard error of the reserve per origin period."""
    f = ldf_volume_weighted(tri)
    cols = list(tri.columns)
    n = len(cols)
    sigma2 = {}
    for k, (a, b) in enumerate(zip(cols[:-1], cols[1:])):
        mask = tri[b].notna()
        c_a, c_b = tri.loc[mask, a], tri.loc[mask, b]
        m = mask.sum()
        if m > 1:
            sigma2[b] = (c_a * (c_b / c_a - f[b]) ** 2).sum() / (m - 1)
        else:
            prev = list(sigma2.values())
            sigma2[b] = min(prev[-1] ** 2 / prev[-2], prev[-2], prev[-1]) if len(prev) >= 2 else 0.0
    full = project_full(tri)
    se = {}
    for o in tri.index:
        row = tri.loc[o].dropna()
        d_last = row.index.max()
        ult = full.loc[o, cols[-1]]
        tot = 0.0
        for b in cols[cols.index(d_last) + 1:]:
            a = cols[cols.index(b) - 1]
            col_sum = tri.loc[tri[b].notna(), a].sum()
            tot += sigma2[b] / f[b] ** 2 * (1 / full.loc[o, a] + 1 / col_sum)
        se[o] = float(np.sqrt(ult ** 2 * tot))
    return pd.Series(se, name="mack_se")


# ------------------------------------------------------------- monitoring
def actual_vs_expected(prev_tri: pd.DataFrame, new_tri: pd.DataFrame) -> pd.DataFrame:
    """Compare the new diagonal with what last period's chain-ladder expected."""
    f = ldf_volume_weighted(prev_tri)
    rows = []
    for o in prev_tri.index:
        prev_row = prev_tri.loc[o].dropna()
        d = prev_row.index.max()
        nxt = d + 1
        if nxt not in f.index or nxt not in new_tri.columns or pd.isna(new_tri.loc[o, nxt]):
            continue
        expected = prev_row.iloc[-1] * f[nxt]
        actual = new_tri.loc[o, nxt]
        rows.append({"origin": o, "dev": nxt, "expected": expected, "actual": actual,
                     "a_minus_e": actual - expected, "ratio": actual / expected})
    out = pd.DataFrame(rows).set_index("origin")
    out["flag"] = (out["ratio"] - 1).abs() > 0.10
    return out


def backtest(tri: pd.DataFrame, holdout: int = 1) -> dict:
    """Drop the latest `holdout` diagonals, refit, and score the projection."""
    last = tri.index.max()
    cut = tri.copy()
    for o in cut.index:
        for d in cut.columns:
            if o + d - 1 > last - holdout:
                cut.loc[o, d] = np.nan
    cut = cut.loc[cut.index <= last - holdout]
    cut = cut.loc[:, cut.notna().any()]          # keep observed dev periods only
    full = project_full(cut)
    errs = []
    for o in cut.index:
        for d in cut.columns:
            if pd.isna(cut.loc[o, d]) and pd.notna(tri.loc[o, d]):
                errs.append((full.loc[o, d] - tri.loc[o, d]) / tri.loc[o, d])
    errs = np.array(errs)
    return {"cells": int(errs.size), "mape": float(np.mean(np.abs(errs))),
            "bias": float(np.mean(errs))}
