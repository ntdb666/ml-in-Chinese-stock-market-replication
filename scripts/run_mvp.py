"""Phase 1 端到端 MVP 闭环运行脚本（20 只代表性中证 500 股票）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    ALL_FACTORS,
    MACRO_FACTORS,
    PROFILES,
    STOCK_FACTORS,
    get_processed_dir,
)
from src.backtest import run_backtest_suite
from src.cv_models import run_walk_forward_models
from src.data_fetch import fetch_mvp_bundle, select_mvp_stocks, verify_back_adjust
from src.evaluate import evaluate_all_factors
from src.factors import build_monthly_panel, prepare_daily_data
from src.preprocess import (
    filter_tradable_universe,
    neutralize_factors,
    rank_scale_cross_section,
)
from src.utils import get_logger, load_parquet, save_parquet

logger = get_logger("run_mvp")


def main() -> None:
    cfg = PROFILES["mvp"]
    logger.info("=== [1/6] 拉取或加载 MVP 原始数据 ===")
    paths = fetch_mvp_bundle(cfg, profile_name="mvp", force=False)

    cons_df = load_parquet(paths["constituents"])
    basic_df = load_parquet(paths["basic"])
    ind_df = load_parquet(paths["industry"])
    kline_df = load_parquet(paths["kline"])
    adj_df = load_parquet(paths["adj"])
    fin_df = load_parquet(paths["financials"])
    bench_df = load_parquet(paths["benchmarks"])
    macro_df = load_parquet(paths["macro"])

    selected_codes = select_mvp_stocks(cons_df, n_stocks=cfg["n_stocks"])
    logger.info(
        f"原始数据规模: kline={kline_df.shape}, adj={adj_df.shape}, "
        f"fin={fin_df.shape}, bench={bench_df.shape}, macro={macro_df.shape}"
    )

    logger.info("=== [2/6] 后复权一致性校验 ===")
    adj_check = verify_back_adjust(
        selected_codes,
        cfg["start_date"],
        cfg["end_date"],
        kline_df,
        adj_df,
    )
    print("\n[后复权校验明细]")
    print(json.dumps(adj_check, ensure_ascii=False, indent=2))

    logger.info("=== [3/6] 预处理日频行情 & 构建月频多因子面板 ===")
    daily_prepared = prepare_daily_data(kline_df, adj_df=adj_df, fin_df=fin_df, basic_df=basic_df)
    print(
        f"[涨跌停统计] open_limit_up={int(daily_prepared['open_at_limit_up'].sum())}, "
        f"open_limit_down={int(daily_prepared['open_at_limit_down'].sum())}, "
        f"close_limit_up={int(daily_prepared['close_at_limit_up'].sum())}, "
        f"close_limit_down={int(daily_prepared['close_at_limit_down'].sum())}, "
        f"suspended={int((daily_prepared['tradestatus'] == 0).sum())}"
    )

    panel = build_monthly_panel(
        daily_prepared=daily_prepared,
        bench_df=bench_df,
        fin_df=fin_df,
        basic_df=basic_df,
        industry_df=ind_df,
        macro_df=macro_df,
        constituents_df=cons_df,
        panel_start=cfg["panel_start"],
        panel_end=cfg["panel_end"],
        mvp_static_fallback=True,  # MVP 仅有一期成分股快照，回退保证 2021-07~2022-05 可测试
    )

    proc_dir = get_processed_dir("mvp")
    panel_path = proc_dir / "panel.parquet"
    save_parquet(panel, panel_path)

    print("\n[MVP 面板各因子缺失率]")
    miss = panel[ALL_FACTORS].isna().mean().sort_values(ascending=False)
    for k, v in miss.items():
        print(f"  {k:15s}: {v*100:5.2f}%")

    logger.info("=== [4/6] 可交易池过滤 & 单因子检验（原始 vs 中性化） ===")
    tradable, filter_stats = filter_tradable_universe(panel, return_stats=True)
    print("\n[过滤留存统计]", filter_stats)

    ic_raw = evaluate_all_factors(tradable, STOCK_FACTORS, ret_col="ret_next_cc", n_groups=5)
    print("\n[单因子检验 - 原始口径 Top 8]")
    print(ic_raw.head(8)[["factor", "n_months", "ic_mean", "icir", "ic_win_rate_pos", "ls_monthly_ret", "monotonicity"]].to_string(index=False))

    neut = neutralize_factors(tradable, STOCK_FACTORS, size_col="mve", industry_col="industry_l1")
    ic_neut = evaluate_all_factors(neut, STOCK_FACTORS, ret_col="ret_next_cc", n_groups=5)
    print("\n[单因子检验 - 行业+市值中性化 Top 8]")
    print(ic_neut.head(8)[["factor", "n_months", "ic_mean", "icir", "ic_win_rate_pos", "ls_monthly_ret", "monotonicity"]].to_string(index=False))

    logger.info("=== [5/6] 截面秩映射 & Walk-Forward 模型训练（Ridge + LightGBM） ===")
    # 股票特征做月度横截面 [-1, 1] 秩映射；宏观特征保留原值（同一月内截面恒定）
    ml_df = rank_scale_cross_section(tradable, STOCK_FACTORS, group_col="signal_month")
    for mc in MACRO_FACTORS:
        if mc in ml_df.columns:
            ml_df[mc] = ml_df[mc].ffill().fillna(0.0)

    cv_cfg = {
        "min_train_months": 18,
        "val_months": 6,
        "step_months": 6,
        "gap_months": 1,
    }
    pred_df, model_summary, fold_logs = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="ret_next_cc",
        models=("ridge", "lgbm"),
        cv_cfg=cv_cfg,
    )
    print("\n[Walk-Forward Fold 明细]")
    for fl in fold_logs:
        print(
            f"  Fold {fl['fold_id']}: train={fl['train_range']} ({fl['n_train']}), "
            f"val={fl['val_range']} ({fl['n_val']}), test={fl['test_range']} ({fl['n_test']})"
        )
    print("\n[MVP 模型 OOS 汇总]")
    print(model_summary.to_string(index=False))

    save_parquet(pred_df, proc_dir / "oos_preds.parquet")

    logger.info("=== [6/6] 日频撮合回测（扣费前 vs 万十五 vs 千二） ===")
    bt_tables = []
    for mname in ("ridge", "lgbm"):
        bt_df, _ = run_backtest_suite(
            pred_df,
            daily_prepared,
            bench_df,
            score_col=f"pred_{mname}",
            top_k=5,
        )
        bt_tables.append(bt_df)
    bt_all = pd.concat(bt_tables, ignore_index=True)
    cols_show = [
        "score_col", "preset", "final_nav", "ann_ret", "sharpe",
        "max_dd", "excess_ann_ret", "info_ratio", "avg_monthly_turnover",
        "blocked_buys", "blocked_sells", "total_trades",
    ]
    print("\n[MVP 回测对比（top_k=5）]")
    print(bt_all[cols_show].to_string(index=False))
    save_parquet(bt_all, proc_dir / "mvp_backtest_summary.parquet")
    logger.info("=== Phase 1 MVP 端到端闭环运行成功 ===")


if __name__ == "__main__":
    main()
