"""防未来函数 / 数据泄漏核心单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.cv_models import ExpandingWalkForwardCV, build_macro_conditioned_features
from src.factors import align_financials_pit, attach_macro_lag1, prepare_daily_data
from src.preprocess import rank_scale_cross_section
from src.utils import ym_add


def test_pit_financial_no_leakage():
    """验证财报按公告日严格向后对齐，缺公告日时回退法定最晚披露日 2024-04-30。"""
    grid = pd.DataFrame(
        {
            "code": ["sh.600000"] * 5 + ["sz.000001"] * 5,
            "month_end_date": pd.to_datetime(
                [
                    "2024-01-31", "2024-02-29", "2024-03-29", "2024-04-30", "2024-05-31",
                    "2024-01-31", "2024-02-29", "2024-03-29", "2024-04-30", "2024-05-31",
                ]
            ),
        }
    )
    fin = pd.DataFrame(
        [
            # 早期已披露 2023Q3
            {"code": "sh.600000", "statDate": "2023-09-30", "pubDate": "2023-10-28", "roeAvg": 0.05, "YOYPNI": 0.10},
            # 2023 年报实际 2024-04-20 披露 -> 2024-01/02/03 不可见，2024-04 起可见
            {"code": "sh.600000", "statDate": "2023-12-31", "pubDate": "2024-04-20", "roeAvg": 0.12, "YOYPNI": 0.20},
            # 缺失 pubDate 的 2023 年报 -> 回退法定最晚日 2024-04-30
            {"code": "sz.000001", "statDate": "2023-09-30", "pubDate": "2023-10-25", "roeAvg": 0.03, "YOYPNI": -0.05},
            {"code": "sz.000001", "statDate": "2023-12-31", "pubDate": pd.NaT, "roeAvg": 0.09, "YOYPNI": 0.15},
        ]
    )

    out = align_financials_pit(grid, fin)
    s1 = out[out["code"] == "sh.600000"].sort_values("month_end_date")
    # 1/2/3 月只能看到 2023Q3 (roe=0.05)
    assert np.allclose(s1["roe"].iloc[:3].to_numpy(), [0.05, 0.05, 0.05])
    # 4/5 月可以看到 2023 年报 (roe=0.12)
    assert np.allclose(s1["roe"].iloc[3:].to_numpy(), [0.12, 0.12])
    assert (s1["fin_pub_date"] <= s1["month_end_date"]).all()

    s2 = out[out["code"] == "sz.000001"].sort_values("month_end_date")
    assert np.allclose(s2["roe"].iloc[:3].to_numpy(), [0.03, 0.03, 0.03])
    assert np.allclose(s2["roe"].iloc[3:].to_numpy(), [0.09, 0.09])
    assert s2["fin_pub_date"].iloc[3] == pd.Timestamp("2024-04-30")


def test_macro_lag_no_leakage():
    """验证宏观变量严格滞后 1 个月：signal_month=2024-06 只能看到 2024-05 数据。"""
    panel = pd.DataFrame(
        {
            "signal_month": ["2024-05", "2024-06", "2024-07"],
            "code": ["sh.600000"] * 3,
        }
    )
    macro = pd.DataFrame(
        {
            "year_month": ["2024-04", "2024-05", "2024-06", "2024-07"],
            "cpi_yoy": [0.3, 0.5, 0.2, 0.9],
            "m2_yoy": [7.2, 7.0, 6.2, 6.8],
        }
    )

    out = attach_macro_lag1(panel, macro).sort_values("signal_month").reset_index(drop=True)
    # 2024-06 行应等于 2024-05 宏观值
    row_06 = out[out["signal_month"] == "2024-06"].iloc[0]
    assert np.isclose(row_06["macro_infl"], 0.5)
    assert np.isclose(row_06["macro_m2gr"], 7.0)

    row_05 = out[out["signal_month"] == "2024-05"].iloc[0]
    assert np.isclose(row_05["macro_infl"], 0.3)
    assert np.isclose(row_05["macro_m2gr"], 7.2)


def test_walk_forward_strict_temporal_order():
    """验证 Expanding Walk-Forward 各 fold 时间严格递增、无标签重叠且测试期无交集。"""
    months = [f"{y:04d}-{m:02d}" for y in range(2018, 2025) for m in range(1, 13)]
    cv = ExpandingWalkForwardCV(min_train_months=24, val_months=6, step_months=12, gap_months=1)
    folds = cv.split(months)
    assert len(folds) >= 3

    seen_test = set()
    prev_test_max = None
    for f in folds:
        assert ym_add(max(f.train_months), 1) < min(f.val_months)
        assert ym_add(max(f.val_months), 1) <= min(f.test_months)
        assert not (seen_test & set(f.test_months))
        if prev_test_max is not None:
            assert min(f.test_months) > prev_test_max
        seen_test.update(f.test_months)
        prev_test_max = max(f.test_months)


def test_cross_sectional_rank_no_time_leakage():
    """修改未来月份的极端值后，历史月份截面秩缩放结果必须完全不变。"""
    df_a = pd.DataFrame(
        {
            "signal_month": ["2024-01"] * 4 + ["2024-02"] * 4,
            "code": ["a", "b", "c", "d"] * 2,
            "f1": [10.0, 20.0, np.nan, 40.0, 1.0, 2.0, 3.0, 4.0],
        }
    )
    df_b = df_a.copy()
    df_b.loc[df_b["signal_month"] == "2024-02", "f1"] = [1e9, -1e9, 5e8, np.nan]

    res_a = rank_scale_cross_section(df_a, ["f1"])
    res_b = rank_scale_cross_section(df_b, ["f1"])

    hist_a = res_a[res_a["signal_month"] == "2024-01"].sort_values("code")["f1"].to_numpy()
    hist_b = res_b[res_b["signal_month"] == "2024-01"].sort_values("code")["f1"].to_numpy()
    assert np.allclose(hist_a, hist_b, atol=0.0)
    # 同时验证缺失值填为 0.0，有效值落在 [-1, 1]
    assert np.isclose(hist_a[2], 0.0)
    assert np.all((hist_a >= -1.0) & (hist_a <= 1.0))


def test_rebuilt_adj_price_immune_to_factor_jump():
    """验证重建的连续后复权价完全免疫上游复权因子表跳变（如 Baostock 2020-11 异常）。"""
    daily_raw = pd.DataFrame(
        [
            {"date": "2020-11-24", "code": "sh.600633", "open": 9.00, "high": 9.10, "low": 8.95, "close": 9.07, "preclose": 9.00, "volume": 1000, "amount": 9070, "turn": 1.0, "tradestatus": 1, "isST": 0},
            # 假设 11-25 复权因子突然跳变 15%，但实际收盘相对 preclose 跌 -0.4410%
            {"date": "2020-11-25", "code": "sh.600633", "open": 9.05, "high": 9.10, "low": 8.98, "close": 9.03, "preclose": 9.07, "volume": 1000, "amount": 9030, "turn": 1.0, "tradestatus": 1, "isST": 0},
            # 假设 11-26 除权日：preclose=4.515, open=4.60, close=4.70（真实涨幅 +4.0975%）
            {"date": "2020-11-26", "code": "sh.600633", "open": 4.60, "high": 4.75, "low": 4.55, "close": 4.70, "preclose": 4.515, "volume": 2000, "amount": 9300, "turn": 1.0, "tradestatus": 1, "isST": 0},
        ]
    )
    adj_bad = pd.DataFrame(
        [
            {"code": "sh.600633", "dividOperateDate": "2019-01-01", "backAdjustFactor": 5.0},
            {"code": "sh.600633", "dividOperateDate": "2020-11-25", "backAdjustFactor": 5.75},
        ]
    )
    prep = prepare_daily_data(daily_raw, adj_df=adj_bad).sort_values("date").reset_index(drop=True)

    # 11-25 收益不受复权因子跳变污染
    expected_r1 = 9.03 / 9.07 - 1.0
    assert np.isclose(prep.loc[1, "ret_d"], expected_r1, atol=1e-12)
    assert np.isclose(prep.loc[1, "adj_close"] / prep.loc[0, "adj_close"] - 1.0, expected_r1, atol=1e-12)

    # 11-26 除权日隔夜收益与日内收益均精确无跳变
    expected_r2 = 4.70 / 4.515 - 1.0
    expected_overnight = 4.60 / 4.515 - 1.0
    expected_intraday = 4.70 / 4.60 - 1.0
    assert np.isclose(prep.loc[2, "ret_d"], expected_r2, atol=1e-12)
    assert np.isclose(prep.loc[2, "adj_open"] / prep.loc[1, "adj_close"] - 1.0, expected_overnight, atol=1e-12)
    assert np.isclose(prep.loc[2, "adj_close"] / prep.loc[2, "adj_open"] - 1.0, expected_intraday, atol=1e-12)


def test_macro_fold_standardization_no_leakage():
    """验证宏观变量 fold 内标准化仅使用训练集统计量，且 Rolling CV 严格防重叠。"""
    tr = pd.DataFrame({"signal_month": ["2020-01", "2020-01", "2020-02", "2020-02"], "idiovol": [0.1, -0.1, 0.2, -0.2], "macro_infl": [2.0, 2.0, 4.0, 4.0]})
    va = pd.DataFrame({"signal_month": ["2020-04", "2020-04"], "idiovol": [0.5, -0.5], "macro_infl": [3.0, 3.0]})
    te1 = pd.DataFrame({"signal_month": ["2020-06", "2020-06"], "idiovol": [0.0, 0.1], "macro_infl": [1.0, 1.0]})
    te2 = te1.copy()
    te2["macro_infl"] = [999.0, 999.0]

    X_tr1, X_va1, _, _ = build_macro_conditioned_features(tr, va, te1, ["idiovol"], ["macro_infl"], add_interactions=True)
    X_tr2, X_va2, _, _ = build_macro_conditioned_features(tr, va, te2, ["idiovol"], ["macro_infl"], add_interactions=True)
    assert np.allclose(X_tr1, X_tr2, atol=0.0)
    assert np.allclose(X_va1, X_va2, atol=0.0)

    # 验证 Rolling CV 严格时间顺序与防重叠（2018-01 ~ 2026-11 共 107 个可兑现信号月 -> 6 个年度 fold）
    months = [f"{y:04d}-{m:02d}" for y in range(2018, 2027) for m in range(1, 13) if not (y == 2026 and m == 12)]
    rcv = ExpandingWalkForwardCV(
        min_train_months=23, val_months=11, step_months=12, gap_months=1,
        window_type="rolling", rolling_train_months=36,
    )
    folds = rcv.split(months)
    assert len(folds) == 6
    for f in folds:
        assert len(f.train_months) <= 36
        assert ym_add(max(f.train_months), 1) < min(f.val_months)
        assert ym_add(max(f.val_months), 1) <= min(f.test_months)
