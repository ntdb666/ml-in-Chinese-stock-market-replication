"""Phase 2 全量中证 500 动态数据并发拉取与数据质量体检脚本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import PROFILES, REPORTS_DIR, get_raw_dir
from src.data_fetch import (
    crosscheck_em_vs_bs_financials,
    fetch_benchmarks,
    fetch_daily_kline_and_adj_parallel,
    fetch_macro_data,
    fetch_quarterly_financials_em,
    fetch_stock_basic_and_industry,
    fetch_zz500_constituents,
    verify_back_adjust,
)
from src.factors import prepare_daily_data
from src.utils import get_logger, load_parquet

logger = get_logger("fetch_full_data")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="拉取中证 500 动态全量数据并生成体检报告")
    p.add_argument("--workers", type=int, default=PROFILES["full"]["n_workers"], help="Baostock 并发进程数")
    p.add_argument("--force", action="store_true", help="忽略缓存强制重拉")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PROFILES["full"]
    raw_dir = get_raw_dir("full")
    shard_dir = raw_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    paths = {
        "constituents": raw_dir / "zz500_constituents.parquet",
        "basic": raw_dir / "stock_basic.parquet",
        "industry": raw_dir / "stock_industry.parquet",
        "kline": raw_dir / "daily_kline.parquet",
        "adj": raw_dir / "adjust_factor.parquet",
        "financials": raw_dir / "quarterly_financials.parquet",
        "benchmarks": raw_dir / "benchmarks.parquet",
        "macro": raw_dir / "macro.parquet",
    }

    # 1. 拉取 24 期中证 500 历史动态成分股
    logger.info("=== [1/6] 拉取中证 500 历史动态成分股（24 期） ===")
    cons_df = fetch_zz500_constituents(
        cfg["constituent_dates"], paths["constituents"], force=args.force
    )
    cons_counts = cons_df.groupby("date")["code"].nunique().to_dict()
    all_codes = sorted(cons_df["code"].dropna().unique().tolist())
    logger.info(
        f"历史成分股快照数={len(cons_counts)}, 各期数量范围="
        f"[{min(cons_counts.values())}, {max(cons_counts.values())}], "
        f"累计去重标的={len(all_codes)} 只"
    )

    # 2. 股票基础信息与证监会行业分类
    logger.info("=== [2/6] 拉取股票基础信息与行业分类 ===")
    basic_df, ind_df = fetch_stock_basic_and_industry(
        all_codes, paths["basic"], paths["industry"], force=args.force
    )

    # 3. 基准指数与宏观数据
    logger.info("=== [3/6] 拉取基准指数与宏观 CPI/M2 ===")
    bench_df = fetch_benchmarks(
        cfg["start_date"], cfg["end_date"], paths["benchmarks"], force=args.force
    )
    macro_df = fetch_macro_data(paths["macro"], force=args.force)

    # 4. AKShare 批量季报 + 与 Baostock MVP 季报交叉校验
    logger.info("=== [4/6] AKShare 批量拉取 47 季财报 & 交叉校验 ===")
    fin_df = fetch_quarterly_financials_em(
        all_codes, cfg["fin_quarters"], shard_dir, paths["financials"], force=args.force
    )
    mvp_bs_fin_path = get_raw_dir("mvp") / "quarterly_financials.parquet"
    fin_crosscheck = crosscheck_em_vs_bs_financials(fin_df, mvp_bs_fin_path)

    # 5. 多进程分片拉取日线与复权因子
    logger.info(f"=== [5/6] 多进程并发拉取 {len(all_codes)} 只股票日线与复权因子 (workers={args.workers}) ===")
    kline_df, adj_df, failed_records = fetch_daily_kline_and_adj_parallel(
        all_codes,
        cfg["start_date"],
        cfg["end_date"],
        shard_dir,
        paths["kline"],
        paths["adj"],
        n_workers=args.workers,
        force=args.force,
    )

    # 6. 生成全量数据质量体检报告
    logger.info("=== [6/6] 生成数据质量体检报告 ===")
    check_cols = [
        "open", "high", "low", "close", "preclose",
        "volume", "amount", "turn", "peTTM", "pbMRQ", "psTTM", "isST", "tradestatus",
    ]
    missing_rates = {
        c: round(float(kline_df[c].isna().mean()), 6)
        for c in check_cols
        if c in kline_df.columns
    }

    # 抽检 5 只高分红股票验证后复权一致性
    if not adj_df.empty:
        top_div_codes = adj_df["code"].value_counts().head(5).index.tolist()
    else:
        top_div_codes = all_codes[:5]
    adj_check = verify_back_adjust(
        top_div_codes, cfg["start_date"], cfg["end_date"], kline_df, adj_df
    )

    # 涨跌停与 ST/停牌统计（抽样或全量，2.5M 行耗时几秒）
    daily_prep = prepare_daily_data(kline_df, adj_df=adj_df, fin_df=fin_df, basic_df=basic_df)
    limit_stats = {
        "open_at_limit_up": int(daily_prep["open_at_limit_up"].sum()),
        "open_at_limit_down": int(daily_prep["open_at_limit_down"].sum()),
        "close_at_limit_up": int(daily_prep["close_at_limit_up"].sum()),
        "close_at_limit_down": int(daily_prep["close_at_limit_down"].sum()),
        "st_row_ratio": round(float((kline_df["isST"] == 1).mean()), 6),
        "suspended_row_ratio": round(float((kline_df["tradestatus"] == 0).mean()), 6),
        "float_mve_missing_ratio": round(float(daily_prep["float_mve"].isna().mean()), 6),
    }

    ind_dist = (
        ind_df["industry_l1"].value_counts().to_dict()
        if (not ind_df.empty and "industry_l1" in ind_df.columns)
        else {}
    )

    audit = {
        "constituents": {
            "n_snapshots": len(cons_counts),
            "per_date_counts": cons_counts,
            "total_unique_codes": len(all_codes),
        },
        "kline": {
            "n_rows": int(len(kline_df)),
            "n_codes_ok": int(kline_df["code"].nunique()) if not kline_df.empty else 0,
            "n_codes_failed": len(failed_records),
            "failed_codes": failed_records,
            "date_min": str(kline_df["date"].min().date()) if not kline_df.empty else None,
            "date_max": str(kline_df["date"].max().date()) if not kline_df.empty else None,
            "missing_rates": missing_rates,
        },
        "adjust_factor": {
            "n_rows": int(len(adj_df)),
            "n_codes_with_div": int(adj_df["code"].nunique()) if not adj_df.empty else 0,
            "back_adjust_check": adj_check,
        },
        "financials_em": {
            "n_rows": int(len(fin_df)),
            "n_codes": int(fin_df["code"].nunique()) if not fin_df.empty else 0,
            "n_quarters": int(fin_df["statDate"].nunique()) if not fin_df.empty else 0,
            "roe_missing_rate": round(float(fin_df["roeAvg"].isna().mean()), 6) if not fin_df.empty else None,
            "yoy_missing_rate": round(float(fin_df["YOYPNI"].isna().mean()), 6) if not fin_df.empty else None,
            "crosscheck_vs_baostock": fin_crosscheck,
        },
        "benchmarks": {
            "n_rows": int(len(bench_df)),
            "codes": sorted(bench_df["code"].unique().tolist()) if not bench_df.empty else [],
            "date_max": str(bench_df["date"].max().date()) if not bench_df.empty else None,
        },
        "macro": {
            "n_rows": int(len(macro_df)),
            "ym_min": str(macro_df["year_month"].min()) if not macro_df.empty else None,
            "ym_max": str(macro_df["year_month"].max()) if not macro_df.empty else None,
        },
        "market_constraints_stats": limit_stats,
        "industry_l1_distribution": ind_dist,
    }

    audit_path = REPORTS_DIR / "data_audit_full.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"体检报告已保存: {audit_path}")
    print("\n=== Phase 2 数据体检摘要 ===")
    print(json.dumps({
        "unique_codes": len(all_codes),
        "kline_rows": audit["kline"]["n_rows"],
        "kline_ok": audit["kline"]["n_codes_ok"],
        "kline_failed": audit["kline"]["n_codes_failed"],
        "date_range": f"{audit['kline']['date_min']} -> {audit['kline']['date_max']}",
        "fin_rows": audit["financials_em"]["n_rows"],
        "fin_crosscheck": fin_crosscheck,
        "limit_stats": limit_stats,
        "back_adjust_max_price_rel_diff": adj_check["max_price_rel_diff"],
        "back_adjust_max_ret_diff": adj_check["max_ret_diff"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
