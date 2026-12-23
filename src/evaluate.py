"""评估指标模块：R²_OOS、月度 RankIC/ICIR/胜率/Newey-West t 值、5/10 组分层单调性与因子相关性矩阵。"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def calc_newey_west_tstat(series: np.ndarray | pd.Series, maxlags: int = 3) -> Tuple[float, float]:
    """计算序列均值的 Newey-West (HAC) 调整 t 统计量与 p 值。"""
    vals = np.asarray(series, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < maxlags + 2:
        return np.nan, np.nan
    X = np.ones((n, 1))
    model = sm.OLS(vals, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return float(model.tvalues[0]), float(model.pvalues[0])


def calc_oos_r2(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> Dict[str, float]:
    """计算论文标准零基准 R²_OOS 与均值基准 R²_OOS（均针对样本外预测）。"""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ok = (~np.isnan(yt)) & (~np.isnan(yp))
    yt = yt[ok]
    yp = yp[ok]
    if len(yt) == 0:
        return {"r2_oos_zero": np.nan, "r2_oos_demean": np.nan, "n_obs": 0}

    sse = float(np.sum((yt - yp) ** 2))
    sst_zero = float(np.sum(yt ** 2))
    sst_demean = float(np.sum((yt - np.mean(yt)) ** 2))
    return {
        "r2_oos_zero": 1.0 - sse / sst_zero if sst_zero > 0 else np.nan,
        "r2_oos_demean": 1.0 - sse / sst_demean if sst_demean > 0 else np.nan,
        "n_obs": int(len(yt)),
    }


def compute_monthly_rank_ic(
    df: pd.DataFrame,
    factor_col: str,
    ret_col: str = "ret_next_cc",
    group_col: str = "signal_month",
    min_obs: int = 5,
) -> pd.Series:
    """计算月度横截面 Spearman RankIC 序列。"""
    ics = {}
    for ym, g in df.groupby(group_col, sort=True):
        sub = g[[factor_col, ret_col]].dropna()
        if len(sub) < min_obs:
            continue
        if sub[factor_col].nunique() < 2 or sub[ret_col].nunique() < 2:
            continue
        corr, _ = stats.spearmanr(sub[factor_col], sub[ret_col])
        if np.isfinite(corr):
            ics[ym] = float(corr)
    return pd.Series(ics, name=factor_col, dtype=float)


def compute_quantile_returns(
    df: pd.DataFrame,
    factor_col: str,
    ret_col: str = "ret_next_cc",
    n_groups: int = 10,
    group_col: str = "signal_month",
) -> pd.DataFrame:
    """按月分组计算等权下期收益（组 1 最小 -> 组 n 最大）。"""
    rows = []
    for ym, g in df.groupby(group_col, sort=True):
        sub = g[[factor_col, ret_col]].dropna().copy()
        if len(sub) < n_groups * 2:
            continue
        r = sub[factor_col].rank(method="first")
        try:
            sub["q"] = pd.qcut(r, q=n_groups, labels=False) + 1
        except ValueError:
            continue
        q_ret = sub.groupby("q")[ret_col].mean()
        row = {group_col: ym}
        for q in range(1, n_groups + 1):
            row[f"G{q}"] = float(q_ret.get(q, np.nan))
        row["LS"] = row[f"G{n_groups}"] - row["G1"]
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_single_factor(
    df: pd.DataFrame,
    factor_col: str,
    ret_col: str = "ret_next_cc",
    n_groups: int = 10,
    group_col: str = "signal_month",
    min_obs: int = 5,
    nw_lags: int = 3,
) -> Dict[str, object]:
    """评估单因子（或模型预测得分）的 IC 指标、Newey-West t 值、分组单调性与多空表现。"""
    ic_s = compute_monthly_rank_ic(df, factor_col, ret_col, group_col, min_obs=min_obs)
    q_df = compute_quantile_returns(df, factor_col, ret_col, n_groups, group_col)

    if len(ic_s) >= 2:
        ic_mean = float(ic_s.mean())
        ic_std = float(ic_s.std(ddof=1))
        icir = ic_mean / ic_std if ic_std > 1e-12 else np.nan
        icir_ann = icir * np.sqrt(12.0) if np.isfinite(icir) else np.nan
        win_rate = float((ic_s > 0).mean()) if ic_mean >= 0 else float((ic_s < 0).mean())
        win_rate_pos = float((ic_s > 0).mean())
        t_stat, p_val = stats.ttest_1samp(ic_s.to_numpy(), 0.0)
        t_stat = float(t_stat)
        p_val = float(p_val)
        nw_t, nw_p = calc_newey_west_tstat(ic_s, maxlags=nw_lags)
    else:
        ic_mean = ic_std = icir = icir_ann = win_rate = win_rate_pos = np.nan
        t_stat = p_val = nw_t = nw_p = np.nan

    ls_mean = ls_ann_ret = ls_sharpe = ls_nw_t = np.nan
    group_means: Dict[str, float] = {}
    group_ann_rets: Dict[str, float] = {}
    monotonicity = np.nan

    if not q_df.empty:
        ls_s = q_df["LS"].dropna()
        if len(ls_s) >= 2:
            ls_mean = float(ls_s.mean())
            ls_std = float(ls_s.std(ddof=1))
            ls_ann_ret = ls_mean * 12.0
            ls_sharpe = (ls_mean / ls_std) * np.sqrt(12.0) if ls_std > 1e-12 else np.nan
            ls_nw_t, _ = calc_newey_west_tstat(ls_s, maxlags=nw_lags)

        g_cols = [f"G{q}" for q in range(1, n_groups + 1)]
        vals = []
        for gc in g_cols:
            m = float(q_df[gc].mean())
            group_means[gc] = m
            group_ann_rets[gc] = m * 12.0
            vals.append(m)
        if not any(np.isnan(vals)):
            mono_corr, _ = stats.spearmanr(np.arange(1, n_groups + 1), vals)
            monotonicity = float(mono_corr)

    return {
        "factor": factor_col,
        "n_months": int(len(ic_s)),
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "icir": icir,
        "icir_ann": icir_ann,
        "ic_win_rate_pos": win_rate_pos,
        "ic_win_rate_abs": win_rate,
        "t_stat": t_stat,
        "p_val": p_val,
        "nw_t_stat": nw_t,
        "nw_p_val": nw_p,
        "ls_monthly_ret": ls_mean,
        "ls_ann_ret": ls_ann_ret,
        "ls_sharpe": ls_sharpe,
        "ls_nw_t_stat": ls_nw_t,
        "monotonicity": monotonicity,
        "group_means": group_means,
        "group_ann_rets": group_ann_rets,
        "ic_series": ic_s,
        "quantile_df": q_df,
    }


def evaluate_all_factors(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    ret_col: str = "ret_next_cc",
    n_groups: int = 10,
    group_col: str = "signal_month",
    min_obs: int = 5,
    include_group_ann: bool = False,
) -> pd.DataFrame:
    """批量评估所有因子并按 |ic_mean| 降序输出汇总表。"""
    records = []
    for col in factor_cols:
        if col not in df.columns:
            continue
        res = evaluate_single_factor(
            df, col, ret_col=ret_col, n_groups=n_groups, group_col=group_col, min_obs=min_obs
        )
        rec = {
            "factor": res["factor"],
            "n_months": res["n_months"],
            "ic_mean": res["ic_mean"],
            "ic_std": res["ic_std"],
            "icir": res["icir"],
            "icir_ann": res["icir_ann"],
            "ic_win_rate_pos": res["ic_win_rate_pos"],
            "t_stat": res["t_stat"],
            "nw_t_stat": res["nw_t_stat"],
            "p_val": res["p_val"],
            "ls_monthly_ret": res["ls_monthly_ret"],
            "ls_ann_ret": res["ls_ann_ret"],
            "ls_sharpe": res["ls_sharpe"],
            "ls_nw_t_stat": res["ls_nw_t_stat"],
            "monotonicity": res["monotonicity"],
        }
        if include_group_ann:
            for gc, gv in res["group_ann_rets"].items():
                rec[f"{gc}_ann"] = gv
        records.append(rec)
    out = pd.DataFrame(records)
    if not out.empty:
        out["abs_ic"] = out["ic_mean"].abs()
        out = out.sort_values("abs_ic", ascending=False).drop(columns=["abs_ic"]).reset_index(drop=True)
    return out


def compute_avg_factor_corr(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    group_col: str = "signal_month",
) -> pd.DataFrame:
    """计算每月横截面 Spearman 相关矩阵并跨月平均。"""
    cols = [c for c in factor_cols if c in df.columns]
    mats = []
    for _, g in df.groupby(group_col, sort=True):
        sub = g[cols]
        if len(sub) < 10:
            continue
        mats.append(sub.corr(method="spearman").to_numpy(dtype=float))
    if not mats:
        return pd.DataFrame(index=cols, columns=cols, dtype=float)
    stacked = np.stack(mats, axis=0)
    with np.errstate(all="ignore"):
        avg = np.nanmean(stacked, axis=0)
    return pd.DataFrame(avg, index=cols, columns=cols)
