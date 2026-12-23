"""实盘级日频盯市、月频调仓回测引擎（处理停牌、开盘涨跌停、顺延卖出与扣费）。"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from config import BENCHMARK_CODES, COST_PRESETS
from src.utils import get_logger

logger = get_logger("backtest")


def _calc_perf_metrics(nav_df: pd.DataFrame) -> Dict[str, float]:
    """根据日频净值表计算年化收益、波动、夏普、最大回撤、超额收益、IR 与月均单边换手。"""
    if nav_df.empty or len(nav_df) < 2:
        return {}
    df = nav_df.sort_values("date").copy()
    r = df["nav"].pct_change().dropna()
    br = df["bench_nav"].pct_change().dropna()
    n_days = len(r)
    ann_factor = 252.0

    total_ret = float(df["nav"].iloc[-1] / df["nav"].iloc[0] - 1.0)
    ann_ret = float((df["nav"].iloc[-1] / df["nav"].iloc[0]) ** (ann_factor / n_days) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(ann_factor)) if n_days > 1 else np.nan
    sharpe = ann_ret / ann_vol if (ann_vol and ann_vol > 1e-12) else np.nan

    running_max = df["nav"].cummax()
    max_dd = float((df["nav"] / running_max - 1.0).min())

    bench_total = float(df["bench_nav"].iloc[-1] / df["bench_nav"].iloc[0] - 1.0)
    bench_ann = float((df["bench_nav"].iloc[-1] / df["bench_nav"].iloc[0]) ** (ann_factor / n_days) - 1.0)

    ex_r = (r - br.reindex(r.index).fillna(0.0))
    ex_ann = float((df["excess_nav"].iloc[-1] / df["excess_nav"].iloc[0]) ** (ann_factor / n_days) - 1.0)
    te = float(ex_r.std(ddof=1) * np.sqrt(ann_factor)) if n_days > 1 else np.nan
    ir = ex_ann / te if (te and te > 1e-12) else np.nan

    # 月均单边换手（卖出额 + 买入额）/ 2 / 调仓前总资产
    df["ym"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")
    monthly_to = df.groupby("ym")["turnover"].sum()
    avg_monthly_turnover = float(monthly_to.mean()) if not monthly_to.empty else 0.0

    return {
        "n_days": int(n_days),
        "total_ret": total_ret,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "bench_total_ret": bench_total,
        "bench_ann_ret": bench_ann,
        "excess_ann_ret": ex_ann,
        "info_ratio": ir,
        "avg_monthly_turnover": avg_monthly_turnover,
    }


def run_monthly_backtest(
    pred_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    score_col: str,
    top_k: int = 5,
    cost_buy: float = 0.0005,
    cost_sell: float = 0.0015,
    initial_capital: float = 1_000_000.0,
    bench_code: str = BENCHMARK_CODES["zz500"],
    backfill_on_limit_up: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    严格防前视的日频盯市、月频调仓回测引擎：
    - t 月末收盘产生信号（signal_month = t），在 t+1 月首个交易日按 adj_open 撮合；
    - 卖出优先：开盘跌停或停牌无法卖出，进入 pending_sells 队列并在后续交易日开盘重试；
    - 买入：开盘涨停或停牌无法买入（记录 blocked_buys），默认留现金，可选顺延递补。
    """
    preds = pred_df.dropna(subset=[score_col]).copy()
    if preds.empty:
        raise ValueError(f"预测表 {score_col} 为空")

    # 预处理日线字典索引，加速按日撮合
    d = daily_df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["ym"] = d["date"].dt.strftime("%Y-%m")
    if "adj_open" not in d.columns:
        d["adj_open"] = d["open"]
    if "adj_close" not in d.columns:
        d["adj_close"] = d["close"]

    b = bench_df[bench_df["code"] == bench_code].copy()
    b["date"] = pd.to_datetime(b["date"])
    b = b.sort_values("date").reset_index(drop=True)
    b_close_map = b.set_index("date")["close"].to_dict()

    # 确定每个 signal_month 对应的首个交易日作为调仓日
    cal_dates = sorted(b["date"].unique())
    cal_ym = pd.Series(cal_dates).dt.strftime("%Y-%m")
    ym_first_day = pd.Series(cal_dates).groupby(cal_ym).min().to_dict()

    rebal_map: Dict[pd.Timestamp, List[str]] = {}
    for sig_ym, grp in preds.groupby("signal_month"):
        # label_month = sig_ym + 1
        y, m = map(int, sig_ym.split("-"))
        lbl_ym = f"{y + 1:04d}-01" if m == 12 else f"{y:04d}-{m + 1:02d}"
        if lbl_ym not in ym_first_day:
            continue
        rday = pd.Timestamp(ym_first_day[lbl_ym])
        ranked = grp.sort_values([score_col, "code"], ascending=[False, True])["code"].tolist()
        rebal_map[rday] = ranked

    if not rebal_map:
        raise ValueError("没有匹配到有效的调仓日")

    start_day = min(rebal_map.keys())
    # 回测结束至最后一个有收益的月份末尾（或日线末尾）
    max_sig_ym = max(preds["signal_month"])
    y_e, m_e = map(int, max_sig_ym.split("-"))
    max_lbl_ym = f"{y_e + 1:04d}-01" if m_e == 12 else f"{y_e:04d}-{m_e + 1:02d}"
    ym_last_day = pd.Series(cal_dates).groupby(cal_ym).max().to_dict()
    end_day = pd.Timestamp(ym_last_day.get(max_lbl_ym, max(d["date"])))

    sim_dates = [dt for dt in cal_dates if start_day <= pd.Timestamp(dt) <= end_day]
    if not sim_dates:
        raise ValueError("模拟交易日历为空")

    # 按日期切分行情快照
    d_win = d[(d["date"] >= start_day) & (d["date"] <= end_day)].copy()
    day_snaps: Dict[pd.Timestamp, pd.DataFrame] = {
        pd.Timestamp(dt): g.set_index("code") for dt, g in d_win.groupby("date")
    }

    cash = float(initial_capital)
    holdings: Dict[str, float] = {}  # code -> shares（按 adj 价计价）
    last_close: Dict[str, float] = {}  # 停牌时用前收盘估值
    pending_sells: Set[str] = set()
    pending_target: Optional[List[str]] = None

    blocked_buys = 0
    blocked_sells = 0
    total_trades = 0
    nav_rows = []
    bench_base = float(b_close_map.get(pd.Timestamp(sim_dates[0]), np.nan))

    for dt in sim_dates:
        ts = pd.Timestamp(dt)
        snap = day_snaps.get(ts)

        def _get_row(code: str):
            if snap is None or code not in snap.index:
                return None
            return snap.loc[code]

        def _can_sell(row) -> bool:
            if row is None:
                return False
            if int(row.get("tradestatus", 0)) != 1:
                return False
            if bool(row.get("open_at_limit_down", False)):
                return False
            px = float(row.get("adj_open", np.nan))
            return np.isfinite(px) and px > 0

        def _can_buy(row) -> bool:
            if row is None:
                return False
            if int(row.get("tradestatus", 0)) != 1:
                return False
            if bool(row.get("open_at_limit_up", False)):
                return False
            px = float(row.get("adj_open", np.nan))
            return np.isfinite(px) and px > 0

        # 估计当日开盘前总资产（用于计算单边换手率）
        open_equity = cash
        for c, sh in holdings.items():
            row = _get_row(c)
            if row is not None and np.isfinite(row.get("adj_open", np.nan)) and float(row["adj_open"]) > 0:
                px = float(row["adj_open"])
            else:
                px = last_close.get(c, 0.0)
            open_equity += sh * px

        day_sell_notional = 0.0
        day_buy_notional = 0.0

        # 1. 新调仓日到达：更新目标名单与待卖队列
        is_rebal = ts in rebal_map
        if is_rebal:
            ranked_codes = rebal_map[ts]
            target_set = set(ranked_codes[:top_k])
            pending_target = ranked_codes
            for c in list(holdings.keys()):
                if c not in target_set:
                    pending_sells.add(c)
            # 若某些原 pending_sells 本期重回目标池，则取消卖出
            pending_sells -= target_set

        # 2. 执行卖出优先（含此前跌停/停牌顺延的待卖出持仓）
        if pending_sells:
            for c in sorted(list(pending_sells)):
                if c not in holdings:
                    pending_sells.discard(c)
                    continue
                row = _get_row(c)
                if _can_sell(row):
                    px = float(row["adj_open"])
                    sh = holdings.pop(c)
                    gross = sh * px
                    cash += gross * (1.0 - cost_sell)
                    day_sell_notional += gross
                    pending_sells.discard(c)
                    total_trades += 1
                else:
                    blocked_sells += 1

        # 3. 调仓日执行买入（等权分配目标预算）
        if is_rebal and pending_target is not None:
            # 重新评估当日开盘总资产（扣除卖出手续费后近似可分配资金）
            cur_equity = cash
            for c, sh in holdings.items():
                row = _get_row(c)
                px = (
                    float(row["adj_open"])
                    if (row is not None and np.isfinite(row.get("adj_open", np.nan)) and float(row["adj_open"]) > 0)
                    else last_close.get(c, 0.0)
                )
                cur_equity += sh * px

            target_weight = 1.0 / max(1, top_k)
            target_budget = cur_equity * target_weight

            # 先筛选目标买入列表（前 top_k，或若开启顺延递补则向下补足）
            candidates = pending_target[:top_k] if not backfill_on_limit_up else pending_target
            buy_list: List[str] = []
            for c in candidates:
                if len(buy_list) >= top_k:
                    break
                if c in holdings:
                    buy_list.append(c)
                    continue
                row = _get_row(c)
                if _can_buy(row):
                    buy_list.append(c)
                else:
                    blocked_buys += 1

            # 仅对未持有的可买目标下单买入
            new_buys = [c for c in buy_list if c not in holdings]
            if new_buys and cash > 1e-6:
                per_cash = min(target_budget, cash / len(new_buys))
                for c in new_buys:
                    row = _get_row(c)
                    px = float(row["adj_open"])
                    # gross * (1 + cost_buy) = per_cash
                    gross = per_cash / (1.0 + cost_buy)
                    if gross <= 0:
                        continue
                    sh = gross / px
                    holdings[c] = sh
                    cash -= gross * (1.0 + cost_buy)
                    day_buy_notional += gross
                    total_trades += 1

        # 4. 收盘盯市估值
        port_equity = cash
        for c, sh in holdings.items():
            row = _get_row(c)
            if row is not None and np.isfinite(row.get("adj_close", np.nan)) and float(row["adj_close"]) > 0:
                px = float(row["adj_close"])
                last_close[c] = px
            else:
                px = last_close.get(c, 0.0)
            port_equity += sh * px

        nav = port_equity / initial_capital
        b_px = float(b_close_map.get(ts, np.nan))
        bench_nav = (b_px / bench_base) if (np.isfinite(b_px) and np.isfinite(bench_base) and bench_base > 0) else np.nan
        excess_nav = nav / bench_nav if (np.isfinite(bench_nav) and bench_nav > 0) else np.nan
        one_way_to = (
            0.5 * (day_sell_notional + day_buy_notional) / open_equity
            if open_equity > 0
            else 0.0
        )

        nav_rows.append(
            {
                "date": ts,
                "equity": port_equity,
                "cash": cash,
                "n_holdings": len(holdings),
                "n_pending_sells": len(pending_sells),
                "nav": nav,
                "bench_nav": bench_nav,
                "excess_nav": excess_nav,
                "turnover": one_way_to,
            }
        )

    nav_df = pd.DataFrame(nav_rows)
    metrics = _calc_perf_metrics(nav_df)
    metrics["blocked_buys"] = int(blocked_buys)
    metrics["blocked_sells"] = int(blocked_sells)
    metrics["total_trades"] = int(total_trades)
    metrics["cost_buy"] = cost_buy
    metrics["cost_sell"] = cost_sell
    metrics["final_nav"] = float(nav_df["nav"].iloc[-1])
    return nav_df, metrics


def run_backtest_suite(
    pred_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    score_col: str,
    top_k: int = 5,
    presets: Optional[Dict[str, Tuple[float, float]]] = None,
    backfill_on_limit_up: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """一键对比扣费前（gross）与扣费后（net_15bps / net_20bps）回测表现。"""
    use_presets = presets or COST_PRESETS
    rows = []
    navs = {}
    for pname, (cb, cs) in use_presets.items():
        nav_df, m = run_monthly_backtest(
            pred_df,
            daily_df,
            bench_df,
            score_col=score_col,
            top_k=top_k,
            cost_buy=cb,
            cost_sell=cs,
            backfill_on_limit_up=backfill_on_limit_up,
        )
        m["preset"] = pname
        m["score_col"] = score_col
        rows.append(m)
        navs[pname] = nav_df
    return pd.DataFrame(rows), navs


def run_long_short_monthly_backtest(
    pred_df: pd.DataFrame,
    score_col: str,
    n_groups: int = 10,
    cost_buy: float = 0.0005,
    cost_sell: float = 0.0015,
    ret_col: str = "ret_next_cc",
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    10 组分层多空（G10 - G1）月频扣费回测引擎（学术因子有效性检验口径）。
    注：A 股实际融券受限，实盘主看多头相对基准超额收益。
    """
    preds = pred_df.dropna(subset=[score_col, ret_col]).copy()
    if preds.empty:
        raise ValueError(f"多空回测输入 {score_col} / {ret_col} 为空")

    prev_w_long: Dict[str, float] = {}
    prev_w_short: Dict[str, float] = {}
    rows = []

    for ym, grp in preds.groupby("signal_month", sort=True):
        sub = grp.copy()
        if len(sub) < n_groups * 2:
            continue
        r = sub[score_col].rank(method="first")
        try:
            sub["q"] = pd.qcut(r, q=n_groups, labels=False) + 1
        except ValueError:
            continue

        long_df = sub[sub["q"] == n_groups]
        short_df = sub[sub["q"] == 1]
        if long_df.empty or short_df.empty:
            continue

        r_long = float(long_df[ret_col].mean())
        r_short = float(short_df[ret_col].mean())
        ls_gross = r_long - r_short

        w_long = {c: 1.0 / len(long_df) for c in long_df["code"]}
        w_short = {c: 1.0 / len(short_df) for c in short_df["code"]}

        all_l = set(prev_w_long) | set(w_long)
        to_long = 0.5 * sum(abs(w_long.get(c, 0.0) - prev_w_long.get(c, 0.0)) for c in all_l)
        all_s = set(prev_w_short) | set(w_short)
        to_short = 0.5 * sum(abs(w_short.get(c, 0.0) - prev_w_short.get(c, 0.0)) for c in all_s)

        prev_w_long = w_long
        prev_w_short = w_short

        cost = (cost_buy + cost_sell) * (to_long + to_short)
        ls_net = ls_gross - cost
        lbl_ym = str(sub["label_month"].iloc[0]) if "label_month" in sub.columns else ym

        rows.append(
            {
                "signal_month": ym,
                "label_month": lbl_ym,
                "r_long": r_long,
                "r_short": r_short,
                "ls_ret_gross": ls_gross,
                "ls_ret_net": ls_net,
                "to_long": to_long,
                "to_short": to_short,
                "cost": cost,
            }
        )

    ls_df = pd.DataFrame(rows)
    if ls_df.empty:
        return ls_df, {}

    ls_df["nav_ls"] = (1.0 + ls_df["ls_ret_net"]).cumprod()
    n_m = len(ls_df)
    r_s = ls_df["ls_ret_net"]
    total_ret = float(ls_df["nav_ls"].iloc[-1] - 1.0)
    ann_ret = float((ls_df["nav_ls"].iloc[-1]) ** (12.0 / n_m) - 1.0)
    ann_vol = float(r_s.std(ddof=1) * np.sqrt(12.0)) if n_m > 1 else np.nan
    sharpe = (float(r_s.mean()) / float(r_s.std(ddof=1))) * np.sqrt(12.0) if (n_m > 1 and r_s.std(ddof=1) > 1e-12) else np.nan
    nav_curve = np.concatenate([[1.0], ls_df["nav_ls"].to_numpy()])
    run_max = np.maximum.accumulate(nav_curve)
    max_dd = float(np.min(nav_curve / run_max - 1.0))

    metrics = {
        "n_months": int(n_m),
        "final_nav": float(ls_df["nav_ls"].iloc[-1]),
        "total_ret": total_ret,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "avg_monthly_to_long": float(ls_df["to_long"].mean()),
        "avg_monthly_to_short": float(ls_df["to_short"].mean()),
        "avg_monthly_to_total": float((ls_df["to_long"] + ls_df["to_short"]).mean()),
        "win_rate": float((r_s > 0).mean()),
    }
    return ls_df, metrics


def calc_yearly_backtest_breakdown(nav_df: pd.DataFrame) -> pd.DataFrame:
    """按自然年拆解日频回测绩效（组合收益、基准收益、超额收益、夏普、最大回撤、IR、月均换手）。"""
    df = nav_df.sort_values("date").copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year.astype(str)
    df["ym"] = df["date"].dt.strftime("%Y-%m")
    df["r"] = df["nav"].pct_change().fillna(0.0)
    df["br"] = df["bench_nav"].pct_change().fillna(0.0)

    rows = []
    for yr, g in df.groupby("year", sort=True):
        n_d = len(g)
        port_ret = float((1.0 + g["r"]).prod() - 1.0)
        bench_ret = float((1.0 + g["br"]).prod() - 1.0)
        excess_ret = float((1.0 + port_ret) / (1.0 + bench_ret) - 1.0) if (1.0 + bench_ret) > 0 else np.nan
        r_g = g["r"]
        ex_g = g["r"] - g["br"]

        ann_vol = float(r_g.std(ddof=1) * np.sqrt(252.0)) if n_d > 1 else np.nan
        sharpe = (float(r_g.mean()) * 252.0) / ann_vol if (ann_vol and ann_vol > 1e-12) else np.nan
        te = float(ex_g.std(ddof=1) * np.sqrt(252.0)) if n_d > 1 else np.nan
        ir = (float(ex_g.mean()) * 252.0) / te if (te and te > 1e-12) else np.nan

        cum_nav = (1.0 + g["r"]).cumprod().to_numpy()
        run_max = np.maximum.accumulate(np.concatenate([[1.0], cum_nav]))[1:]
        max_dd = float(np.min(cum_nav / run_max - 1.0))

        m_to = float(g.groupby("ym")["turnover"].sum().mean())
        rows.append(
            {
                "year": yr,
                "n_days": int(n_d),
                "port_ret": port_ret,
                "bench_ret": bench_ret,
                "excess_ret": excess_ret,
                "ann_vol": ann_vol,
                "sharpe": sharpe,
                "max_dd": max_dd,
                "info_ratio": ir,
                "avg_monthly_turnover": m_to,
            }
        )
    return pd.DataFrame(rows)
