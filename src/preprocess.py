"""截面预处理模块：可交易股票池过滤、[-1, 1] 截面秩映射（防跨月泄漏）、行业+市值中性化。"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from config import MIN_LIST_DAYS
from src.utils import get_logger

logger = get_logger("preprocess")


def filter_tradable_universe(
    panel_df: pd.DataFrame,
    min_list_days: int = MIN_LIST_DAYS,
    return_stats: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, Dict[str, int]]:
    """在 t 月末截面执行可交易约束过滤：当期成分股、非 ST、上市满 120 日、月末非停牌。"""
    df = panel_df.copy()
    stats: Dict[str, int] = {"raw_rows": len(df)}

    if "in_universe" in df.columns:
        df = df[df["in_universe"].fillna(False)]
    stats["after_universe"] = len(df)

    if "isST" in df.columns:
        df = df[df["isST"].fillna(0) == 0]
    stats["after_non_st"] = len(df)

    if "ipoDate" in df.columns:
        me = pd.to_datetime(df["month_end_date"])
        ipo = pd.to_datetime(df["ipoDate"], errors="coerce")
        list_days = (me - ipo).dt.days
        df = df[list_days >= min_list_days]
    stats["after_list_days"] = len(df)

    if "tradestatus" in df.columns:
        df = df[df["tradestatus"].fillna(0) == 1]
    stats["after_trading"] = len(df)

    df = df.reset_index(drop=True)
    logger.info(
        "可交易池过滤统计: "
        f"raw={stats['raw_rows']} -> universe={stats['after_universe']} "
        f"-> nonST={stats['after_non_st']} -> list>={min_list_days}d={stats['after_list_days']} "
        f"-> trading={stats['after_trading']}"
    )
    if return_stats:
        return df, stats
    return df


def rank_scale_cross_section(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    group_col: str = "signal_month",
) -> pd.DataFrame:
    """严格按单月截面将非缺失值按秩映射到 [-1, 1]，缺失值填充 0.0（截面中位数）。"""
    out = df.copy()
    cols = [c for c in feature_cols if c in out.columns]
    if not cols:
        return out

    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    for _, idx in out.groupby(group_col, sort=False).groups.items():
        for col in cols:
            s = out.loc[idx, col]
            n_valid = int(s.notna().sum())
            if n_valid >= 2:
                ranks = s.rank(method="average", na_option="keep")
                scaled = 2.0 * (ranks - 1.0) / (n_valid - 1.0) - 1.0
                out.loc[idx, col] = scaled.fillna(0.0).to_numpy(dtype=float)
            else:
                out.loc[idx, col] = 0.0
    return out.reset_index(drop=True)


def _winsorize_series(s: pd.Series, low_q: float = 0.01, high_q: float = 0.99) -> pd.Series:
    valid = s.dropna()
    if len(valid) < 5:
        return s
    lo = valid.quantile(low_q)
    hi = valid.quantile(high_q)
    return s.clip(lower=lo, upper=hi)


def neutralize_factors(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    size_col: str = "mve",
    industry_col: str = "industry_l1",
    group_col: str = "signal_month",
) -> pd.DataFrame:
    """月度截面缩尾 [1%, 99%] 后，对行业哑变量 + 对数市值做 OLS 取残差（mve 仅做行业中性化）。"""
    out = df.copy()
    cols = [c for c in factor_cols if c in out.columns]
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    for _, idx in out.groupby(group_col, sort=False).groups.items():
        g = out.loc[idx]
        has_ind = industry_col in g.columns and g[industry_col].nunique(dropna=True) > 1
        ind_dummies = (
            pd.get_dummies(g[industry_col].fillna("UNKNOWN"), drop_first=False, dtype=float)
            if has_ind
            else pd.DataFrame(index=g.index)
        )
        has_size = size_col in g.columns and g[size_col].notna().sum() >= 5

        for col in cols:
            y = _winsorize_series(g[col])
            x_parts = []
            if not ind_dummies.empty:
                x_parts.append(ind_dummies)
            if has_size and col != size_col:
                sz = _winsorize_series(pd.to_numeric(g[size_col], errors="coerce"))
                x_parts.append(sz.rename("__size__"))
            if not x_parts:
                out.loc[idx, col] = y.to_numpy(dtype=float)
                continue

            X = pd.concat(x_parts, axis=1)
            if ind_dummies.empty:
                X["__const__"] = 1.0
            valid = y.notna() & X.notna().all(axis=1)
            if valid.sum() <= X.shape[1] + 2:
                out.loc[idx, col] = y.to_numpy(dtype=float)
                continue

            X_mat = X.loc[valid].to_numpy(dtype=float)
            y_vec = y.loc[valid].to_numpy(dtype=float)
            beta, *_ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
            resid = y_vec - X_mat @ beta
            res_series = pd.Series(np.nan, index=g.index, dtype=float)
            res_series.loc[valid] = resid
            out.loc[idx, col] = res_series.to_numpy(dtype=float)

    return out.reset_index(drop=True)
