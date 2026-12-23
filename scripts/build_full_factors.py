"""Phase 3 全量中证 500 因子面板构建、复权重建校验与双口径 10 组分层单因子检验脚本。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    ALL_FACTORS,
    FACTOR_GROUPS,
    MACRO_FACTORS,
    PROFILES,
    REPORTS_DIR,
    STOCK_FACTORS,
    get_processed_dir,
    get_raw_dir,
)
from src.data_fetch import BaostockSession, _rs_to_df
from src.evaluate import compute_avg_factor_corr, evaluate_all_factors
from src.factors import build_monthly_panel, prepare_daily_data
from src.preprocess import (
    filter_tradable_universe,
    neutralize_factors,
    rank_scale_cross_section,
)
from src.utils import get_logger, load_parquet, save_parquet

logger = get_logger("build_full_factors")


def verify_rebuilt_returns_vs_bs_af1(
    daily_prepared: pd.DataFrame,
    codes: list[str],
    start_date: str,
    end_date: str,
) -> dict:
    """校验重建后的纯净日收益 ret_d 与 Baostock adjustflag=1 日收益率误差（应 < 1e-4）。"""
    details = []
    max_diff_all = 0.0
    with BaostockSession():
        for code in codes:
            rs = bs.query_history_k_data_plus(
                code,
                "date,close,preclose,tradestatus",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="1",
            )
            bf = _rs_to_df(rs)
            bf["date"] = pd.to_datetime(bf["date"])
            for col in ("close", "preclose", "tradestatus"):
                bf[col] = pd.to_numeric(bf[col], errors="coerce")
            bf["ret_af1"] = np.where(
                (bf["tradestatus"] == 1) & (bf["preclose"] > 0),
                bf["close"] / bf["preclose"] - 1.0,
                np.nan,
            )
            sub = daily_prepared.loc[
                daily_prepared["code"] == code, ["date", "tradestatus", "ret_d"]
            ].copy()
            cmp = sub.merge(bf[["date", "ret_af1"]], on="date", how="inner")
            cmp = cmp[cmp["tradestatus"] == 1]
            diff = (cmp["ret_d"] - cmp["ret_af1"]).abs().dropna()
            d_max = float(diff.max()) if not diff.empty else 0.0
            d_mean = float(diff.mean()) if not diff.empty else 0.0
            max_diff_all = max(max_diff_all, d_max)
            details.append(
                {"code": code, "n_days": int(len(cmp)), "max_ret_diff": d_max, "mean_ret_diff": d_mean}
            )
    res = {
        "codes_checked": codes,
        "max_ret_diff": max_diff_all,
        "passed": bool(max_diff_all < 1e-4),
        "details": details,
    }
    logger.info(
        f"重建日收益校验完成: max_ret_diff={max_diff_all:.3e}, passed={res['passed']}"
    )
    return res


def main() -> None:
    t0 = time.time()
    cfg = PROFILES["full"]
    raw_dir = get_raw_dir("full")
    proc_dir = get_processed_dir("full")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=== [1/5] 加载全量原始缓存并重建纯净连续复权价 ===")
    cons_df = load_parquet(raw_dir / "zz500_constituents.parquet")
    basic_df = load_parquet(raw_dir / "stock_basic.parquet")
    ind_df = load_parquet(raw_dir / "stock_industry.parquet")
    kline_df = load_parquet(raw_dir / "daily_kline.parquet")
    adj_df = load_parquet(raw_dir / "adjust_factor.parquet")
    fin_df = load_parquet(raw_dir / "quarterly_financials.parquet")
    bench_df = load_parquet(raw_dir / "benchmarks.parquet")
    macro_df = load_parquet(raw_dir / "macro.parquet")

    daily_prep = prepare_daily_data(kline_df, adj_df=adj_df, fin_df=fin_df, basic_df=basic_df)
    logger.info(f"日频预处理完成: shape={daily_prep.shape} ({time.time()-t0:.1f}s)")

    # 校验此前暴露 2020-11 异常的三只高分红股
    adj_verify = verify_rebuilt_returns_vs_bs_af1(
        daily_prep,
        ["sh.601607", "sh.600633", "sh.600655"],
        cfg["start_date"],
        cfg["end_date"],
    )
    print("\n[复权重建后日收益校验]")
    print(json.dumps(adj_verify, ensure_ascii=False, indent=2))
    if not adj_verify["passed"]:
        raise RuntimeError(f"复权重建校验未通过: max_ret_diff={adj_verify['max_ret_diff']}")

    # 保存精简版 daily_prepared.parquet 供 Phase 4/5 快速加载
    keep_daily_cols = [
        "date", "code", "open", "close", "preclose",
        "adj_open", "adj_close", "ret_d",
        "tradestatus", "isST",
        "open_at_limit_up", "open_at_limit_down",
        "close_at_limit_up", "close_at_limit_down",
        "float_mve",
    ]
    save_parquet(daily_prep[keep_daily_cols], proc_dir / "daily_prepared.parquet")
    logger.info(f"已保存精简 daily_prepared.parquet ({time.time()-t0:.1f}s)")

    # 2. 构建全量月频面板（严格使用历史动态成分股，无幸存者偏差）
    logger.info("=== [2/5] 构建 2018-01 ~ 2026-12 全量月频多因子面板 ===")
    panel_raw = build_monthly_panel(
        daily_prepared=daily_prep,
        bench_df=bench_df,
        fin_df=fin_df,
        basic_df=basic_df,
        industry_df=ind_df,
        macro_df=macro_df,
        constituents_df=cons_df,
        panel_start=cfg["panel_start"],
        panel_end=cfg["panel_end"],
        mvp_static_fallback=False,
    )
    save_parquet(panel_raw, proc_dir / "panel_raw.parquet")

    # 3. 可交易池过滤 & 截面秩映射
    logger.info("=== [3/5] 可交易池过滤与单月截面 [-1, 1] 秩映射 ===")
    tradable, filter_stats = filter_tradable_universe(panel_raw, return_stats=True)
    save_parquet(tradable, proc_dir / "panel_tradable.parquet")

    ml_ready = rank_scale_cross_section(tradable, STOCK_FACTORS, group_col="signal_month")
    for mc in MACRO_FACTORS:
        if mc in ml_ready.columns:
            ml_ready[mc] = ml_ready[mc].ffill().fillna(0.0)
    save_parquet(ml_ready, proc_dir / "panel_ml_ready.parquet")

    monthly_counts = tradable.groupby("signal_month")["code"].nunique()
    miss_rates = {
        c: round(float(tradable[c].isna().mean()), 5)
        for c in ALL_FACTORS
        if c in tradable.columns
    }
    print(f"\n[可交易池月均股票数] min={monthly_counts.min()}, median={monthly_counts.median():.0f}, max={monthly_counts.max()}, n_months={len(monthly_counts)}")
    print("[可交易面板各因子缺失率 (降序前 10)]")
    for k, v in sorted(miss_rates.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {k:15s}: {v*100:5.2f}%")

    # 4. 双口径 10 组分层单因子严谨检验（2018-01 ~ 2026-11 可兑现样本）
    logger.info("=== [4/5] 双口径 10 组分层单因子检验（原始 vs 行业+市值中性化） ===")
    eval_df = tradable.dropna(subset=["ret_next_cc"]).copy()
    ic_raw = evaluate_all_factors(
        eval_df, STOCK_FACTORS, ret_col="ret_next_cc", n_groups=10, include_group_ann=True
    )
    ic_raw.to_csv(REPORTS_DIR / "single_factor_raw_10g.csv", index=False, encoding="utf-8-sig")

    neut_df = neutralize_factors(eval_df, STOCK_FACTORS, size_col="mve", industry_col="industry_l1")
    ic_neut = evaluate_all_factors(
        neut_df, STOCK_FACTORS, ret_col="ret_next_cc", n_groups=10, include_group_ann=True
    )
    ic_neut.to_csv(REPORTS_DIR / "single_factor_neut_10g.csv", index=False, encoding="utf-8-sig")

    # 5. 分阶段衰减对比（2018-2020 vs 2021-2026）& 21×21 相关性矩阵
    logger.info("=== [5/5] 分阶段衰减对比 & 21x21 相关性矩阵 ===")
    e_1820 = eval_df[eval_df["signal_month"] <= "2020-12"]
    e_2126 = eval_df[eval_df["signal_month"] >= "2021-01"]
    n_1820 = neut_df[neut_df["signal_month"] <= "2020-12"]
    n_2126 = neut_df[neut_df["signal_month"] >= "2021-01"]

    r_1820 = evaluate_all_factors(e_1820, STOCK_FACTORS, n_groups=10).set_index("factor")
    r_2126 = evaluate_all_factors(e_2126, STOCK_FACTORS, n_groups=10).set_index("factor")
    nt_1820 = evaluate_all_factors(n_1820, STOCK_FACTORS, n_groups=10).set_index("factor")
    nt_2126 = evaluate_all_factors(n_2126, STOCK_FACTORS, n_groups=10).set_index("factor")

    decay_rows = []
    for f in STOCK_FACTORS:
        decay_rows.append(
            {
                "factor": f,
                "raw_ic_1820": float(r_1820.loc[f, "ic_mean"]),
                "raw_ic_2126": float(r_2126.loc[f, "ic_mean"]),
                "raw_icir_ann_1820": float(r_1820.loc[f, "icir_ann"]),
                "raw_icir_ann_2126": float(r_2126.loc[f, "icir_ann"]),
                "raw_ls_ann_1820": float(r_1820.loc[f, "ls_ann_ret"]),
                "raw_ls_ann_2126": float(r_2126.loc[f, "ls_ann_ret"]),
                "neut_ic_1820": float(nt_1820.loc[f, "ic_mean"]),
                "neut_ic_2126": float(nt_2126.loc[f, "ic_mean"]),
                "neut_icir_ann_1820": float(nt_1820.loc[f, "icir_ann"]),
                "neut_icir_ann_2126": float(nt_2126.loc[f, "icir_ann"]),
                "abs_ic_delta_neut": float(abs(nt_2126.loc[f, "ic_mean"]) - abs(nt_1820.loc[f, "ic_mean"])),
            }
        )
    decay_df = pd.DataFrame(decay_rows)
    decay_df.to_csv(REPORTS_DIR / "single_factor_decay_1820_vs_2126.csv", index=False, encoding="utf-8-sig")

    corr_df = compute_avg_factor_corr(eval_df, STOCK_FACTORS)
    corr_df.to_csv(REPORTS_DIR / "factor_corr_matrix.csv", encoding="utf-8-sig")

    # 四大类平均 |RankIC|
    group_avg = {}
    raw_idx = ic_raw.set_index("factor")
    neut_idx = ic_neut.set_index("factor")
    for gname, flist in FACTOR_GROUPS.items():
        group_avg[gname] = {
            "raw_mean_abs_ic": round(float(raw_idx.loc[flist, "ic_mean"].abs().mean()), 5),
            "neut_mean_abs_ic": round(float(neut_idx.loc[flist, "ic_mean"].abs().mean()), 5),
            "raw_mean_abs_icir_ann": round(float(raw_idx.loc[flist, "icir_ann"].abs().mean()), 4),
            "neut_mean_abs_icir_ann": round(float(neut_idx.loc[flist, "icir_ann"].abs().mean()), 4),
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "back_adjust_rebuild_check": adj_verify,
        "panel_raw_shape": list(panel_raw.shape),
        "panel_tradable_shape": list(tradable.shape),
        "eval_months_range": f"{eval_df['signal_month'].min()} -> {eval_df['signal_month'].max()}",
        "eval_n_months": int(eval_df["signal_month"].nunique()),
        "monthly_stock_count": {
            "min": int(monthly_counts.min()),
            "median": float(monthly_counts.median()),
            "max": int(monthly_counts.max()),
        },
        "filter_stats": filter_stats,
        "missing_rates": miss_rates,
        "group_avg_metrics": group_avg,
        "top10_raw": ic_raw.head(10)[
            ["factor", "ic_mean", "icir_ann", "nw_t_stat", "ic_win_rate_pos", "ls_ann_ret", "ls_sharpe", "monotonicity"]
        ].to_dict(orient="records"),
        "top10_neut": ic_neut.head(10)[
            ["factor", "ic_mean", "icir_ann", "nw_t_stat", "ic_win_rate_pos", "ls_ann_ret", "ls_sharpe", "monotonicity"]
        ].to_dict(orient="records"),
    }
    (REPORTS_DIR / "phase3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== [原始口径 10 组 Top 12] ===")
    print(
        ic_raw.head(12)[
            ["factor", "n_months", "ic_mean", "icir_ann", "nw_t_stat", "ic_win_rate_pos", "ls_ann_ret", "ls_sharpe", "monotonicity"]
        ].to_string(index=False)
    )
    print("\n=== [行业+市值中性化 10 组 Top 12] ===")
    print(
        ic_neut.head(12)[
            ["factor", "n_months", "ic_mean", "icir_ann", "nw_t_stat", "ic_win_rate_pos", "ls_ann_ret", "ls_sharpe", "monotonicity"]
        ].to_string(index=False)
    )
    print("\n=== [四大类因子平均 |RankIC|] ===")
    print(json.dumps(group_avg, ensure_ascii=False, indent=2))
    print("\n=== [2018-2020 vs 2021-2026 衰减对比（按中性化 |IC| 变化排序）] ===")
    print(
        decay_df.sort_values("abs_ic_delta_neut").to_string(index=False)
    )
    logger.info(f"=== Phase 3 全部完成，总耗时 {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
