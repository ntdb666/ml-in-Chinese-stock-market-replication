"""回测引擎核心约束单元测试：涨跌停拦截、顺延卖出与交易成本扣除。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import run_long_short_monthly_backtest, run_monthly_backtest
from src.factors import prepare_daily_data


def _make_synth_data():
    """构造 2024-01 至 2024-03 的合成日线，覆盖开盘涨停买不进与开盘跌停卖不出顺延卖出。"""
    dates = pd.to_datetime(
        [
            # 2024-01 月末信号日
            "2024-01-31",
            # 2024-02 调仓月（2/1 调仓日）
            "2024-02-01", "2024-02-02", "2024-02-29",
            # 2024-03 调仓月（3/1 调仓日：stock A 跌停卖不出，3/4 打开跌停成功卖出；stock C 正常买入）
            "2024-03-01", "2024-03-04", "2024-03-29",
        ]
    )
    rows = []
    # stock A：正常买入持有，2024-03-01 开盘跌停(9.00)，2024-03-04 打开跌停(8.80 -> 9.20, preclose=9.00)
    a_prices = [
        (10.0, 10.0, 10.0),
        (10.0, 10.0, 10.0),
        (10.0, 10.0, 10.0),
        (10.0, 10.0, 10.0),
        (9.00, 9.00, 10.0),  # 3/1 开盘跌停
        (9.10, 9.20, 9.00),  # 3/4 打开跌停可卖
        (9.20, 9.20, 9.20),
    ]
    # stock B：2024-02-01 开盘涨停(11.00, preclose=10.00)，买入应被拦截
    b_prices = [
        (10.0, 10.0, 10.0),
        (11.0, 11.0, 10.0),  # 2/1 开盘涨停
        (11.0, 11.0, 11.0),
        (11.0, 11.0, 11.0),
        (11.0, 11.0, 11.0),
        (11.0, 11.0, 11.0),
        (11.0, 11.0, 11.0),
    ]
    # stock C：正常交易
    c_prices = [(10.0, 10.0, 10.0)] * len(dates)

    for code, plist in [("sh.600001", a_prices), ("sh.600002", b_prices), ("sh.600003", c_prices)]:
        for dt, (op, cl, pc) in zip(dates, plist):
            rows.append(
                {
                    "date": dt,
                    "code": code,
                    "open": op,
                    "high": max(op, cl),
                    "low": min(op, cl),
                    "close": cl,
                    "preclose": pc,
                    "volume": 100000.0,
                    "amount": 1000000.0,
                    "turn": 1.0,
                    "tradestatus": 1,
                    "isST": 0,
                }
            )
    daily_raw = pd.DataFrame(rows)
    daily = prepare_daily_data(daily_raw)

    bench = pd.DataFrame(
        {
            "date": dates,
            "code": "sh.000905",
            "close": [100.0] * len(dates),
        }
    )
    return daily, bench


def test_limit_up_buy_blocked_and_limit_down_sell_deferred():
    """验证涨停无法买入、跌停无法卖出并顺延至打开跌停次日开盘卖出。"""
    daily, bench = _make_synth_data()
    # 2024-01 信号：选中 A 和 B (top_k=2)，但 B 在 2/1 开盘涨停买不进
    # 2024-02 信号：切换为 C 和 B (这里让 C 高分，B 在 3/1 正常买入；A 在 3/1 开盘跌停无法卖出，3/4 打开卖出)
    preds = pd.DataFrame(
        [
            {"signal_month": "2024-01", "code": "sh.600001", "score": 10.0},
            {"signal_month": "2024-01", "code": "sh.600002", "score": 9.0},
            {"signal_month": "2024-01", "code": "sh.600003", "score": 1.0},
            {"signal_month": "2024-02", "code": "sh.600003", "score": 10.0},
            {"signal_month": "2024-02", "code": "sh.600002", "score": 9.0},
            {"signal_month": "2024-02", "code": "sh.600001", "score": 1.0},
        ]
    )

    nav_df, metrics = run_monthly_backtest(
        preds,
        daily,
        bench,
        score_col="score",
        top_k=2,
        cost_buy=0.0,
        cost_sell=0.0,
        initial_capital=1_000_000.0,
        backfill_on_limit_up=False,
    )

    # 2/1 B 涨停买入被拦截
    assert metrics["blocked_buys"] == 1
    # 2/1 结束后仅持有 A（1 只，半仓 500,000 + 半仓现金 500,000）
    row_0201 = nav_df[nav_df["date"] == pd.Timestamp("2024-02-01")].iloc[0]
    assert row_0201["n_holdings"] == 1
    assert np.isclose(row_0201["cash"], 500_000.0, atol=1e-6)

    # 3/1 A 跌停卖不出，挂起待卖出
    assert metrics["blocked_sells"] == 1
    row_0301 = nav_df[nav_df["date"] == pd.Timestamp("2024-03-01")].iloc[0]
    assert row_0301["n_pending_sells"] == 1

    # 3/4 A 在开盘价 9.10 卖出成功，待卖清零
    row_0304 = nav_df[nav_df["date"] == pd.Timestamp("2024-03-04")].iloc[0]
    assert row_0304["n_pending_sells"] == 0
    # A 买入 500,000 / 10 = 50,000 股，3/4 以 9.10 卖出得到 455,000；
    # 组合损失 = 50,000 * (10 - 9.10) = 45,000，终值应为 955,000
    assert np.isclose(nav_df["equity"].iloc[-1], 955_000.0, atol=1e-6)


def test_transaction_cost_deduction():
    """验证扣费后净值严格递减且单笔交易费率误差 < 1e-8。"""
    daily, bench = _make_synth_data()
    # 全程无涨跌停干扰：2024-01 买 C，2024-02 换到 B（3/1 价格恒定 10/11）
    # 为简化精算，只买 C（2024-01 -> 2024-02，价格全程 10.0）
    preds = pd.DataFrame(
        [
            {"signal_month": "2024-01", "code": "sh.600003", "score": 10.0},
            {"signal_month": "2024-02", "code": "sh.600002", "score": 10.0},
        ]
    )

    _, m_gross = run_monthly_backtest(
        preds, daily, bench, score_col="score", top_k=1, cost_buy=0.0, cost_sell=0.0, initial_capital=1_000_000.0
    )
    _, m_15 = run_monthly_backtest(
        preds, daily, bench, score_col="score", top_k=1, cost_buy=0.0005, cost_sell=0.0010, initial_capital=1_000_000.0
    )
    _, m_20 = run_monthly_backtest(
        preds, daily, bench, score_col="score", top_k=1, cost_buy=0.0005, cost_sell=0.0015, initial_capital=1_000_000.0
    )

    assert m_20["final_nav"] < m_15["final_nav"] < m_gross["final_nav"]

    # 精算验证：买 C(10->10) -> 卖 C(10) -> 买 B(11->11)
    # gross * (1+cb) = 1 => 持仓价值 = 1/(1+cb)
    # 卖出得 = (1-cs)/(1+cb)
    # 再买入持有价值 = (1-cs)/(1+cb)^2
    cb, cs = 0.0005, 0.0015
    expected_nav_20 = (1.0 - cs) / ((1.0 + cb) ** 2)
    assert abs(m_20["final_nav"] - expected_nav_20) < 1e-8


def test_long_short_backtest_cost_monotonicity():
    """验证多空月频扣费回测净值严格递减且换手精确。"""
    rows = []
    # 20 只股票，2 个月，第 2 个月排序完全翻转 => 单边换手 1.0
    for i in range(20):
        rows.append({"signal_month": "2024-01", "label_month": "2024-02", "code": f"s{i:02d}", "score": float(i), "ret_next_cc": 0.001 * i})
        rows.append({"signal_month": "2024-02", "label_month": "2024-03", "code": f"s{i:02d}", "score": float(19 - i), "ret_next_cc": 0.001 * (19 - i)})
    df = pd.DataFrame(rows)

    ls_g, mg = run_long_short_monthly_backtest(df, "score", n_groups=10, cost_buy=0.0, cost_sell=0.0)
    ls_15, m15 = run_long_short_monthly_backtest(df, "score", n_groups=10, cost_buy=0.0005, cost_sell=0.0010)
    ls_20, m20 = run_long_short_monthly_backtest(df, "score", n_groups=10, cost_buy=0.0005, cost_sell=0.0015)

    assert m20["final_nav"] < m15["final_nav"] < mg["final_nav"]
    # 首月建仓 to_long=0.5, 次月完全翻转 to_long=1.0
    assert np.isclose(ls_g["to_long"].iloc[0], 0.5)
    assert np.isclose(ls_g["to_long"].iloc[1], 1.0)
    assert np.isclose(ls_g["to_short"].iloc[1], 1.0)
