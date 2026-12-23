"""因子工程模块：日频纯净复权重建与涨跌停处理、季报 PIT 严格对齐、向量化 21 股票因子 + 4 宏观变量 + 前瞻收益标签。"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import BENCHMARK_CODES, MACRO_FACTORS, STOCK_FACTORS
from src.utils import get_logger, ym_add

logger = get_logger("factors")


def _statutory_deadline(stat_date: pd.Timestamp) -> pd.Timestamp:
    """根据报告期计算 A 股保守法定最晚披露日。"""
    if pd.isna(stat_date):
        return pd.NaT
    y, m = stat_date.year, stat_date.month
    if m == 3:
        return pd.Timestamp(year=y, month=4, day=30)
    if m == 6:
        return pd.Timestamp(year=y, month=8, day=31)
    if m == 9:
        return pd.Timestamp(year=y, month=10, day=31)
    if m == 12:
        return pd.Timestamp(year=y + 1, month=4, day=30)
    return stat_date + pd.Timedelta(days=120)


def compute_effective_pub_date(fin_df: pd.DataFrame) -> pd.Series:
    """计算严格防泄漏的有效公告日：有效 pubDate >= statDate 时用 pubDate，否则用法定最晚披露日。"""
    stat_dt = pd.to_datetime(fin_df["statDate"], errors="coerce")
    pub_dt = pd.to_datetime(fin_df["pubDate"], errors="coerce")
    statutory = stat_dt.apply(_statutory_deadline)
    valid_pub = pub_dt.notna() & stat_dt.notna() & (pub_dt >= stat_dt)
    return pub_dt.where(valid_pub, statutory)


def prepare_daily_data(
    daily_df: pd.DataFrame,
    adj_df: Optional[pd.DataFrame] = None,
    fin_df: Optional[pd.DataFrame] = None,
    basic_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """预处理日频行情：使用交易所精确除权参考价 close/preclose-1 重建连续复权价（免疫上游复权因子跳变）。"""
    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    # 可选保留原始 backAdjustFactor 备查（不再用于计算收益或复权价）
    if adj_df is not None and not adj_df.empty:
        a = adj_df.copy()
        a["dividOperateDate"] = pd.to_datetime(a["dividOperateDate"])
        a = a.dropna(subset=["dividOperateDate", "backAdjustFactor"]).sort_values(
            ["dividOperateDate", "code"]
        )
        merged = pd.merge_asof(
            df.sort_values(["date", "code"]),
            a[["code", "dividOperateDate", "backAdjustFactor"]],
            left_on="date",
            right_on="dividOperateDate",
            by="code",
            direction="backward",
        )
        merged["backAdjustFactor"] = merged["backAdjustFactor"].fillna(1.0)
        df = merged.drop(columns=["dividOperateDate"]).sort_values(["code", "date"]).reset_index(drop=True)
    else:
        df["backAdjustFactor"] = 1.0

    # 1. 纯净日收益率：正常交易日用 close / preclose - 1.0（交易所精确除权除息参考价口径），停牌日 NaN
    is_trading = df["tradestatus"].fillna(0) == 1
    preclose_ok = df["preclose"].where(df["preclose"] > 0, np.nan)
    close_ok = df["close"].where(df["close"] > 0, np.nan)
    df["ret_d"] = np.where(
        is_trading & preclose_ok.notna() & close_ok.notna(),
        close_ok / preclose_ok - 1.0,
        np.nan,
    )

    # 2. 基于纯净日收益率重建连续后复权价指数（彻底免疫 Baostock 2020-11 复权因子批量重算跳变）
    if "adj_close" not in df.columns or "adj_open" not in df.columns:
        is_first_in_code = df.groupby("code").cumcount() == 0
        # 首日与停牌日不累乘收益
        ret_cum = np.where(
            (~is_first_in_code) & is_trading & np.isfinite(df["ret_d"]),
            df["ret_d"],
            0.0,
        )
        cum_factor = (
            pd.Series(1.0 + ret_cum, index=df.index)
            .groupby(df["code"], sort=False)
            .cumprod()
        )
        first_close = (
            close_ok.groupby(df["code"], sort=False).transform("first").fillna(1.0)
        )
        rebuilt_close = first_close * cum_factor
        # 复权开盘价：精确保证隔夜收益 adj_open[t]/adj_close[t-1]-1 == open[t]/preclose[t]-1
        # 与日内收益 adj_close[t]/adj_open[t]-1 == close[t]/open[t]-1
        rebuilt_open = np.where(
            close_ok.notna() & (df["open"] > 0),
            rebuilt_close * (df["open"] / close_ok),
            rebuilt_close,
        )
        if "adj_close" not in df.columns:
            df["adj_close"] = rebuilt_close
        if "adj_open" not in df.columns:
            df["adj_open"] = rebuilt_open

    # 3. 流通市值 float_mve（不复权口径反推 + 前值填充 + 财报 liqaShare 兜底）
    raw_mve = np.where(
        is_trading & (df["turn"] > 0) & (df["volume"] > 0) & (df["close"] > 0),
        df["close"] * df["volume"] / (df["turn"] / 100.0),
        np.nan,
    )
    df["float_mve"] = pd.Series(raw_mve, index=df.index)
    df["float_mve"] = df.groupby("code", sort=False)["float_mve"].ffill()

    if fin_df is not None and not fin_df.empty and "liqaShare" in fin_df.columns:
        f = fin_df[["code", "statDate", "pubDate", "liqaShare"]].copy()
        f["effective_pub_date"] = compute_effective_pub_date(f)
        f = f.dropna(subset=["effective_pub_date", "liqaShare"]).sort_values(
            ["effective_pub_date", "code"]
        )
        if not f.empty:
            tmp = pd.merge_asof(
                df[["code", "date"]].sort_values(["date", "code"]),
                f[["code", "effective_pub_date", "liqaShare"]],
                left_on="date",
                right_on="effective_pub_date",
                by="code",
                direction="backward",
            ).sort_values(["code", "date"]).reset_index(drop=True)
            fallback_mve = tmp["liqaShare"] * df["close"]
            df["float_mve"] = df["float_mve"].fillna(fallback_mve)

    # 4. 精确涨跌停价与标记（不复权价格）
    is_st = df["isST"].fillna(0) == 1
    is_gem = df["code"].str.startswith(("sz.300", "sz.301")) & (
        df["date"] >= pd.Timestamp("2020-08-24")
    )
    is_star = df["code"].str.startswith("sh.688")
    is_bj = df["code"].str.startswith("bj.")

    lim = np.where(
        is_bj,
        0.30,
        np.where(is_gem | is_star, 0.20, np.where(is_st, 0.05, 0.10)),
    )
    preclose = df["preclose"].where(df["preclose"] > 0, np.nan)
    df["limit_pct"] = lim
    df["limit_up"] = np.floor(preclose * (1.0 + lim) * 100.0 + 0.5) / 100.0
    df["limit_down"] = np.floor(preclose * (1.0 - lim) * 100.0 + 0.5) / 100.0

    eps = 1e-4
    df["open_at_limit_up"] = is_trading & df["limit_up"].notna() & (df["open"] >= df["limit_up"] - eps)
    df["open_at_limit_down"] = is_trading & df["limit_down"].notna() & (df["open"] <= df["limit_down"] + eps)
    df["close_at_limit_up"] = is_trading & df["limit_up"].notna() & (df["close"] >= df["limit_up"] - eps)
    df["close_at_limit_down"] = is_trading & df["limit_down"].notna() & (df["close"] <= df["limit_down"] + eps)

    df["year_month"] = df["date"].dt.strftime("%Y-%m")
    return df


def _prepare_financials_pit_table(fin_df: pd.DataFrame) -> pd.DataFrame:
    """为财报计算有效公告日与严格防前视的连续盈利增长季度数 nincr。"""
    if fin_df.empty:
        return pd.DataFrame(
            columns=["code", "effective_pub_date", "statDate", "roe", "nincr", "ni_yoy", "totalShare", "liqaShare"]
        )
    f = fin_df.copy()
    f["statDate"] = pd.to_datetime(f["statDate"], errors="coerce")
    f["effective_pub_date"] = compute_effective_pub_date(f)
    f = f.dropna(subset=["code", "statDate", "effective_pub_date"]).copy()

    yoy_pni = pd.to_numeric(f["YOYPNI"], errors="coerce") if "YOYPNI" in f.columns else pd.Series(np.nan, index=f.index)
    yoy_ni = pd.to_numeric(f["YOYNI"], errors="coerce") if "YOYNI" in f.columns else pd.Series(np.nan, index=f.index)
    f["ni_yoy"] = yoy_pni.fillna(yoy_ni)
    f["roe"] = pd.to_numeric(f["roeAvg"], errors="coerce") if "roeAvg" in f.columns else np.nan
    for col in ("totalShare", "liqaShare"):
        f[col] = pd.to_numeric(f[col], errors="coerce") if col in f.columns else np.nan

    f = f.sort_values(["code", "effective_pub_date", "statDate"]).reset_index(drop=True)

    # 按披露时点严格计算 nincr（只看该条记录披露时点已可见且报告期 <= 当前报告期的季度）
    nincr_vals = np.full(len(f), np.nan, dtype=float)
    for _, grp in f.groupby("code", sort=False):
        idxs = grp.index.to_numpy()
        stat_arr = grp["statDate"].to_numpy()
        pub_arr = grp["effective_pub_date"].to_numpy()
        yoy_arr = grp["ni_yoy"].to_numpy(dtype=float)

        for i in range(len(idxs)):
            cur_pub = pub_arr[i]
            cur_stat = stat_arr[i]
            mask = (pub_arr <= cur_pub) & (stat_arr <= cur_stat)
            vis_stats = stat_arr[mask]
            vis_yoys = yoy_arr[mask]
            order = np.argsort(vis_stats)[::-1]
            seen = set()
            streak = 0
            has_valid = False
            for j in order:
                s = vis_stats[j]
                if s in seen:
                    continue
                seen.add(s)
                val = vis_yoys[j]
                if np.isnan(val):
                    break
                has_valid = True
                if val > 0:
                    streak += 1
                    if streak >= 8:
                        break
                else:
                    break
            if has_valid:
                nincr_vals[idxs[i]] = float(streak)

    f["nincr"] = nincr_vals
    keep_cols = ["code", "effective_pub_date", "statDate", "roe", "nincr", "ni_yoy", "totalShare", "liqaShare"]
    return f[keep_cols].drop_duplicates(subset=["code", "effective_pub_date", "statDate"]).reset_index(drop=True)


def align_financials_pit(monthly_grid: pd.DataFrame, fin_df: pd.DataFrame) -> pd.DataFrame:
    """将季度财务指标按 effective_pub_date <= month_end_date 严格向后对齐至月末截面。"""
    grid = monthly_grid.copy()
    grid["month_end_date"] = pd.to_datetime(grid["month_end_date"])
    if fin_df is None or fin_df.empty:
        for c in ("roe", "nincr", "ni_yoy", "totalShare", "liqaShare"):
            grid[c] = np.nan
        return grid

    pit = _prepare_financials_pit_table(fin_df)
    pit = (
        pit.sort_values(["code", "effective_pub_date", "statDate"])
        .drop_duplicates(subset=["code", "effective_pub_date"], keep="last")
        .sort_values(["effective_pub_date", "code"])
        .reset_index(drop=True)
    )

    grid_sorted = grid.sort_values(["month_end_date", "code"]).reset_index(drop=True)
    merged = pd.merge_asof(
        grid_sorted,
        pit[["code", "effective_pub_date", "statDate", "roe", "nincr", "ni_yoy", "totalShare", "liqaShare"]].rename(
            columns={"effective_pub_date": "fin_pub_date", "statDate": "fin_stat_date"}
        ),
        left_on="month_end_date",
        right_on="fin_pub_date",
        by="code",
        direction="backward",
    )
    return merged.sort_values(["code", "month_end_date"]).reset_index(drop=True)


def attach_macro_lag1(panel_df: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
    """将 CPI/M2 宏观指标严格滞后 1 个月挂载至 signal_month（t 月末只见 t-1 月宏观值）。"""
    out = panel_df.copy()
    if macro_df is None or macro_df.empty:
        out["macro_infl"] = np.nan
        out["macro_m2gr"] = np.nan
        return out

    m = macro_df[["year_month", "cpi_yoy", "m2_yoy"]].copy()
    m = m.drop_duplicates(subset=["year_month"]).rename(
        columns={
            "year_month": "macro_ref_month",
            "cpi_yoy": "macro_infl",
            "m2_yoy": "macro_m2gr",
        }
    )
    out["macro_ref_month"] = out["signal_month"].apply(lambda s: ym_add(s, -1))
    out = out.merge(m, on="macro_ref_month", how="left")
    return out


def _rolling_beta_idiovol(
    df_stock: pd.DataFrame,
    mkt_ret_series: pd.Series,
    month_end_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """在每个月末时点，仅使用 date <= month_end_date 的窗口计算 volatility、beta 与 idiovol。"""
    s = df_stock.sort_values("date")
    s_mkt = s["date"].map(mkt_ret_series)
    r_i = s["ret_d"].to_numpy(dtype=float)
    r_m = s_mkt.to_numpy(dtype=float)
    dates = s["date"].to_numpy()

    rows = []
    for me in month_end_dates:
        end_pos = int(np.searchsorted(dates, np.datetime64(me), side="right"))
        if end_pos == 0:
            rows.append((me, np.nan, np.nan, np.nan))
            continue

        # volatility: 过去 21 个交易日（至少 15 天有效）
        w_vol = r_i[max(0, end_pos - 21) : end_pos]
        valid_vol = w_vol[~np.isnan(w_vol)]
        vol_val = float(np.std(valid_vol, ddof=1)) if len(valid_vol) >= 15 else np.nan

        # beta: 过去 120 个交易日（至少 60 天有效）
        ri_120 = r_i[max(0, end_pos - 120) : end_pos]
        rm_120 = r_m[max(0, end_pos - 120) : end_pos]
        ok_b = (~np.isnan(ri_120)) & (~np.isnan(rm_120))
        if ok_b.sum() >= 60:
            x = rm_120[ok_b]
            y = ri_120[ok_b]
            var_x = np.var(x, ddof=1)
            beta_val = float(np.cov(x, y, ddof=1)[0, 1] / var_x) if var_x > 1e-12 else np.nan
        else:
            beta_val = np.nan

        # idiovol: 过去 60 个交易日 CAPM 残差标准差（至少 30 天有效）
        ri_60 = r_i[max(0, end_pos - 60) : end_pos]
        rm_60 = r_m[max(0, end_pos - 60) : end_pos]
        ok_i = (~np.isnan(ri_60)) & (~np.isnan(rm_60))
        if ok_i.sum() >= 30:
            x = rm_60[ok_i]
            y = ri_60[ok_i]
            var_x = np.var(x, ddof=1)
            if var_x > 1e-12:
                b = np.cov(x, y, ddof=1)[0, 1] / var_x
                a = np.mean(y) - b * np.mean(x)
                resid = y - (a + b * x)
                idio_val = float(np.std(resid, ddof=1))
            else:
                idio_val = np.nan
        else:
            idio_val = np.nan

        rows.append((me, vol_val, beta_val, idio_val))

    return pd.DataFrame(rows, columns=["month_end_date", "volatility", "beta", "idiovol"])


def _safe_inv(series: pd.Series) -> pd.Series:
    """安全倒数：0 或非有限值置 NaN。"""
    s = pd.to_numeric(series, errors="coerce")
    out = np.where((s != 0) & np.isfinite(s), 1.0 / s, np.nan)
    res = pd.Series(out, index=series.index, dtype=float)
    return res.replace([np.inf, -np.inf], np.nan)


def build_monthly_panel(
    daily_prepared: pd.DataFrame,
    bench_df: pd.DataFrame,
    fin_df: pd.DataFrame,
    basic_df: pd.DataFrame,
    industry_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    constituents_df: Optional[pd.DataFrame] = None,
    panel_start: Optional[str] = None,
    panel_end: Optional[str] = None,
    mvp_static_fallback: bool = False,
) -> pd.DataFrame:
    """构建月频多因子面板（向量化提速，严格防未来函数）及下一期收益标签。"""
    df = daily_prepared.sort_values(["code", "date"]).copy()
    if "year_month" not in df.columns:
        df["year_month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")

    # 市场基准日频数据（上证指数用于 beta/idiovol/svar；中证500用于超额收益基准）
    sse = bench_df[bench_df["code"] == BENCHMARK_CODES["sse"]].copy()
    sse["date"] = pd.to_datetime(sse["date"])
    sse["year_month"] = sse["date"].dt.strftime("%Y-%m")
    sse = sse.sort_values("date")
    mkt_ret_series = sse.set_index("date")["ret_d"]

    cal = sse[["date", "year_month"]].drop_duplicates().sort_values("date")
    month_trading_days = cal.groupby("year_month")["date"].count().to_dict()
    month_end_map = cal.groupby("year_month")["date"].max().to_dict()
    month_start_map = cal.groupby("year_month")["date"].min().to_dict()

    svar_map = (
        sse.groupby("year_month")["ret_d"]
        .apply(lambda s: float((s.dropna() ** 2).mean()) if s.notna().any() else np.nan)
        .to_dict()
    )

    zz500 = bench_df[bench_df["code"] == BENCHMARK_CODES["zz500"]].copy()
    zz500["date"] = pd.to_datetime(zz500["date"])
    zz500["year_month"] = zz500["date"].dt.strftime("%Y-%m")
    zz500 = zz500.sort_values("date")
    zz_me = zz500.groupby("year_month").last().reset_index()[["year_month", "close"]]
    zz_me["bench_ret_next_cc"] = zz_me["close"].shift(-1) / zz_me["close"] - 1.0
    bench_ret_map = zz_me.set_index("year_month")["bench_ret_next_cc"].to_dict()

    # 1. 向量化月内聚合流动性/动量/估值指标（严格按 code, year_month 分组，不跨月）
    is_active = (df["tradestatus"].fillna(0) == 1) & (df["volume"].fillna(0) > 0)
    df["is_active_int"] = is_active.astype(np.int32)
    df["amt_act"] = np.where(is_active, df["amount"], np.nan)
    df["log_amt_act"] = np.where(is_active & (df["amount"] > 0), np.log(df["amount"] + 1.0), np.nan)
    df["turn_act"] = np.where(is_active, df["turn"], np.nan)
    df["ret_act"] = np.where(is_active & np.isfinite(df["ret_d"]), df["ret_d"], np.nan)
    df["log1p_ret_act"] = np.where(
        is_active & np.isfinite(df["ret_d"]) & (df["ret_d"] > -0.999999),
        np.log1p(np.maximum(df["ret_d"], -0.999999)),
        np.nan,
    )
    df["amihud_act"] = np.where(
        is_active & (df["amount"] > 0) & np.isfinite(df["ret_d"]),
        df["ret_d"].abs() / (df["amount"] / 1e6),
        np.nan,
    )

    grp_keys = ["code", "year_month"]
    g = df.groupby(grp_keys, sort=True)

    agg = g.agg(
        n_rows=("date", "count"),
        n_active=("is_active_int", "sum"),
        amt_sum=("amt_act", "sum"),
        n_log_amt=("log_amt_act", "count"),
        std_dolvol=("log_amt_act", "std"),
        turn=("turn_act", "mean"),
        n_turn=("turn_act", "count"),
        std_turn=("turn_act", "std"),
        turn_sum_pct=("turn_act", "sum"),
        n_amihud=("amihud_act", "count"),
        ill=("amihud_act", "mean"),
        n_ret=("ret_act", "count"),
        log_ret_sum=("log1p_ret_act", "sum"),
        maxret=("ret_act", "max"),
        float_mve=("float_mve", "last"),
        peTTM=("peTTM", "last"),
        pbMRQ=("pbMRQ", "last"),
        psTTM=("psTTM", "last"),
        isST=("isST", "last"),
        tradestatus=("tradestatus", "last"),
        last_adj_close=("adj_close", "last"),
        first_adj_open=("adj_open", "first"),
        last_date=("date", "last"),
        first_date=("date", "first"),
    ).reset_index()

    agg = agg.rename(columns={"year_month": "signal_month"})
    agg["month_end_date"] = agg["signal_month"].map(month_end_map).fillna(agg["last_date"])
    agg["month_start_date"] = agg["signal_month"].map(month_start_map).fillna(agg["first_date"])

    # 严格施加最少有效天数条件，与 Phase 1 完全等价
    agg["dolvol"] = np.where(agg["n_active"] > 0, np.log(agg["amt_sum"].clip(lower=0.0) + 1.0), np.nan)
    agg["std_dolvol"] = np.where(agg["n_log_amt"] >= 5, agg["std_dolvol"], np.nan)
    agg["turn"] = np.where(agg["n_turn"] > 0, agg["turn"], np.nan)
    agg["std_turn"] = np.where(agg["n_turn"] >= 5, agg["std_turn"], np.nan)
    agg["ill"] = np.where(agg["n_amihud"] >= 5, agg["ill"], np.nan)

    # Liu (2006) zerotrade
    n_mkt = agg["signal_month"].map(month_trading_days).fillna(agg["n_rows"]).to_numpy(dtype=float)
    zero_days = np.maximum(0.0, n_mkt - agg["n_active"].to_numpy(dtype=float))
    turn_sum = agg["turn_sum_pct"].fillna(0.0).to_numpy(dtype=float) / 100.0
    zt = np.full(len(agg), np.nan, dtype=float)
    pos_mkt = n_mkt > 0
    pos_turn = pos_mkt & (turn_sum > 0)
    zero_turn = pos_mkt & (turn_sum <= 0)
    zt[pos_turn] = (zero_days[pos_turn] + (1.0 / turn_sum[pos_turn]) / 480000.0) * (21.0 / n_mkt[pos_turn])
    zt[zero_turn] = 21.0
    agg["zerotrade"] = zt

    agg["mom1m"] = np.where(agg["n_ret"] >= 1, np.expm1(agg["log_ret_sum"]), np.nan)
    agg["maxret"] = np.where(agg["n_ret"] >= 1, agg["maxret"], np.nan)
    agg["mve"] = np.where(
        agg["float_mve"].notna() & (agg["float_mve"] > 0),
        np.log(agg["float_mve"].where(agg["float_mve"] > 0, np.nan)),
        np.nan,
    )
    agg["ep"] = _safe_inv(agg["peTTM"])
    agg["bm"] = _safe_inv(agg["pbMRQ"])
    agg["sp"] = _safe_inv(agg["psTTM"])
    agg["isST"] = agg["isST"].fillna(0).astype(int)
    agg["tradestatus"] = agg["tradestatus"].fillna(0).astype(int)

    keep_base = [
        "signal_month", "month_end_date", "month_start_date", "code",
        "dolvol", "std_dolvol", "turn", "std_turn", "ill", "zerotrade",
        "mom1m", "maxret", "mve", "ep", "bm", "sp",
        "isST", "tradestatus", "last_adj_close", "first_adj_open",
    ]
    panel = agg[keep_base].sort_values(["code", "signal_month"]).reset_index(drop=True)

    # 2. 跨月滚动特征（atr, mom6m, mom12m, chmom）——严格只用 t 及之前月份
    # 使用对数收益滚动求和替代 rolling.apply(np.prod)，向量化提速 50 倍且完全等价
    panel["log1p_mom1m"] = np.where(
        panel["mom1m"].notna() & (panel["mom1m"] > -0.999999),
        np.log1p(np.maximum(panel["mom1m"], -0.999999)),
        np.nan,
    )
    pg = panel.groupby("code", sort=False)

    hist_turn_mean = pg["turn"].transform(lambda s: s.shift(1).rolling(12, min_periods=6).mean())
    panel["atr"] = np.where(hist_turn_mean > 0, panel["turn"] / hist_turn_mean - 1.0, np.nan)

    log_m6 = pg["log1p_mom1m"].transform(lambda s: s.shift(1).rolling(6, min_periods=4).sum())
    log_m12 = pg["log1p_mom1m"].transform(lambda s: s.shift(1).rolling(12, min_periods=8).sum())
    cnt_m6 = pg["log1p_mom1m"].transform(lambda s: s.shift(1).rolling(6, min_periods=4).count())
    cnt_m12 = pg["log1p_mom1m"].transform(lambda s: s.shift(1).rolling(12, min_periods=8).count())
    panel["mom6m"] = np.where(cnt_m6 >= 4, np.expm1(log_m6), np.nan)
    panel["mom12m"] = np.where(cnt_m12 >= 8, np.expm1(log_m12), np.nan)
    panel["chmom"] = panel["mom6m"] - pg["mom6m"].shift(6)

    # 严格前瞻标签：t 月末预测 t+1 月收益
    panel["next_signal_month"] = pg["signal_month"].shift(-1)
    panel["ret_next_cc"] = pg["last_adj_close"].shift(-1) / panel["last_adj_close"] - 1.0
    panel["ret_next_oo"] = pg["first_adj_open"].shift(-2) / pg["first_adj_open"].shift(-1) - 1.0

    # 防止断档月造成跨月错误标签
    panel["label_month"] = panel["signal_month"].apply(lambda s: ym_add(s, 1))
    panel["ret_next_cc"] = np.where(
        panel["next_signal_month"] == panel["label_month"],
        panel["ret_next_cc"],
        np.nan,
    )
    panel["bench_ret_next_cc"] = panel["signal_month"].map(bench_ret_map)
    panel["excess_ret_next_cc"] = panel["ret_next_cc"] - panel["bench_ret_next_cc"]

    # 3. 风险波动率特征（volatility, beta, idiovol）——按每个月末严格截取历史窗口
    # 先只计算需要保留区间及之前的必要月份（或全量计算，1324 只股票约 10-20s）
    min_ym_keep = panel_start
    risk_panel = panel if min_ym_keep is None else panel[panel["signal_month"] >= min_ym_keep]
    me_by_code = risk_panel.groupby("code")["month_end_date"].unique().to_dict()

    risk_frames = []
    for code, g_stk in df.groupby("code", sort=False):
        if code not in me_by_code:
            continue
        sub_me = pd.DatetimeIndex(sorted(me_by_code[code]))
        rf = _rolling_beta_idiovol(g_stk, mkt_ret_series, sub_me)
        rf["code"] = code
        risk_frames.append(rf)
    risk_df = pd.concat(risk_frames, ignore_index=True) if risk_frames else pd.DataFrame(
        columns=["month_end_date", "volatility", "beta", "idiovol", "code"]
    )
    panel = panel.merge(risk_df, on=["code", "month_end_date"], how="left")

    # 4. 季度财务指标 Point-in-Time 对齐（roe, nincr）
    panel = align_financials_pit(panel, fin_df)

    # 5. 基础信息（ipoDate）与行业分类（industry_l1）
    if basic_df is not None and not basic_df.empty:
        b = basic_df[["code", "ipoDate", "outDate"]].drop_duplicates(subset=["code"]).copy()
        b["ipoDate"] = pd.to_datetime(b["ipoDate"], errors="coerce")
        panel = panel.merge(b, on="code", how="left")
    else:
        panel["ipoDate"] = pd.NaT

    if industry_df is not None and not industry_df.empty:
        ind = industry_df[["code", "industry", "industry_l1"]].drop_duplicates(subset=["code"]).copy()
        panel = panel.merge(ind, on="code", how="left")
        panel["industry_l1"] = panel["industry_l1"].fillna("UNKNOWN")
    else:
        panel["industry"] = "UNKNOWN"
        panel["industry_l1"] = "UNKNOWN"

    # 6. 动态股票池标记 in_universe
    if constituents_df is not None and not constituents_df.empty:
        c = constituents_df.copy()
        c["date"] = pd.to_datetime(c["date"])
        cons_dates = sorted(c["date"].unique())
        cons_sets = {d: set(g_c["code"].unique()) for d, g_c in c.groupby("date")}

        in_uni = np.zeros(len(panel), dtype=bool)
        for ym, idxs in panel.groupby("signal_month").groups.items():
            me = pd.Timestamp(month_end_map.get(ym, panel.loc[idxs[0], "month_end_date"]))
            eligible = [d for d in cons_dates if d <= me]
            if eligible:
                use_d = eligible[-1]
                uni_set = cons_sets[use_d]
                in_uni[idxs] = panel.loc[idxs, "code"].isin(uni_set).to_numpy()
            elif mvp_static_fallback:
                use_d = cons_dates[0]
                uni_set = cons_sets[use_d]
                in_uni[idxs] = panel.loc[idxs, "code"].isin(uni_set).to_numpy()
        panel["in_universe"] = in_uni
    else:
        panel["in_universe"] = True

    # 7. 宏观条件变量
    panel = attach_macro_lag1(panel, macro_df)
    panel["macro_svar"] = panel["signal_month"].map(svar_map)
    tradable_mask = (
        panel["in_universe"]
        & (panel["isST"] == 0)
        & (panel["tradestatus"] == 1)
    )
    bm_mkt_map = panel.loc[tradable_mask].groupby("signal_month")["bm"].median().to_dict()
    panel["macro_bm"] = panel["signal_month"].map(bm_mkt_map)

    # 8. 截取目标面板区间
    if panel_start is not None:
        panel = panel[panel["signal_month"] >= panel_start]
    if panel_end is not None:
        panel = panel[panel["signal_month"] <= panel_end]

    panel = panel.sort_values(["signal_month", "code"]).reset_index(drop=True)
    drop_cols = ["next_signal_month", "macro_ref_month", "last_adj_close", "first_adj_open", "log1p_mom1m"]
    panel = panel.drop(columns=[c for c in drop_cols if c in panel.columns])

    # 清理极端 inf
    for col in STOCK_FACTORS + MACRO_FACTORS:
        if col in panel.columns:
            panel[col] = panel[col].replace([np.inf, -np.inf], np.nan)

    logger.info(
        f"月频面板构建完成: shape={panel.shape}, "
        f"months={panel['signal_month'].nunique()} ({panel['signal_month'].min()} -> {panel['signal_month'].max()}), "
        f"stocks={panel['code'].nunique()}"
    )
    return panel
