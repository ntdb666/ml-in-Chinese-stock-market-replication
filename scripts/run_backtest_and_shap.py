"""Phase 5 实盘扣费日频回测、多空 10 组扣费回测、2021-2026 衰减归因与精确 OOS TreeSHAP 分析脚本。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    BENCHMARK_CODES,
    COST_PRESETS,
    FACTOR_GROUPS,
    REPORTS_DIR,
    STOCK_FACTORS,
    get_processed_dir,
    get_raw_dir,
)
from src.backtest import (
    calc_yearly_backtest_breakdown,
    run_backtest_suite,
    run_long_short_monthly_backtest,
    run_monthly_backtest,
)
from src.evaluate import compute_monthly_rank_ic
from src.utils import get_logger, load_parquet, save_parquet

logger = get_logger("run_backtest_and_shap")

MODELS = [
    ("ew_tier1", "pred_ew_tier1"),
    ("ols", "pred_ols"),
    ("ridge", "pred_ridge"),
    ("elasticnet", "pred_elasticnet"),
    ("lgbm", "pred_lgbm"),
    ("mlp", "pred_mlp"),
    ("ml_ensemble", "pred_ml_ensemble"),
]


def _factor_group_map() -> dict[str, str]:
    m = {}
    for gname, flist in FACTOR_GROUPS.items():
        for f in flist:
            m[f] = gname
    return m


def main() -> None:
    t0 = time.time()
    proc_dir = get_processed_dir("full")
    raw_dir = get_raw_dir("full")
    nav_dir = proc_dir / "backtest_navs"
    nav_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("加载 OOS 预测、日频行情、基准指数、SHAP 与可交易面板...")
    pred_df = load_parquet(proc_dir / "oos_preds_rank.parquet")
    daily_df = load_parquet(proc_dir / "daily_prepared.parquet")
    bench_df = load_parquet(raw_dir / "benchmarks.parquet")
    shap_df = load_parquet(proc_dir / "lgbm_rank_oos_shap.parquet")
    tradable_df = load_parquet(proc_dir / "panel_tradable.parquet")
    ml_df = load_parquet(proc_dir / "panel_ml_ready.parquet")

    # 1. 多头增强日频撮合回测（top_k=50，覆盖 2021-01 ~ 2026-12）
    logger.info("=== [1/4] 全模型多头日频撮合回测（top_k=50，gross / net_15bps / net_20bps） ===")
    lo_rows = []
    yearly_rows = []
    max_abs_daily_ret = 0.0

    for mlabel, pcol in MODELS:
        bt_df, navs = run_backtest_suite(
            pred_df,
            daily_df,
            bench_df,
            score_col=pcol,
            top_k=50,
            presets=COST_PRESETS,
            backfill_on_limit_up=False,
        )
        bt_df.insert(0, "model", mlabel)
        lo_rows.append(bt_df)

        for pname in ("gross", "net_20bps"):
            ndf = navs[pname]
            save_parquet(ndf, nav_dir / f"nav_{mlabel}_{pname}.parquet")
            dr = ndf["nav"].pct_change().abs().max()
            if pd.notna(dr):
                max_abs_daily_ret = max(max_abs_daily_ret, float(dr))

        # 分年度绩效拆解（net_20bps 主口径）
        yb = calc_yearly_backtest_breakdown(navs["net_20bps"])
        yb.insert(0, "model", mlabel)
        yearly_rows.append(yb)

    lo_all = pd.concat(lo_rows, ignore_index=True)
    lo_all.to_csv(REPORTS_DIR / "backtest_long_only_top50.csv", index=False, encoding="utf-8-sig")

    yearly_all = pd.concat(yearly_rows, ignore_index=True)
    yearly_all.to_csv(REPORTS_DIR / "backtest_yearly_breakdown.csv", index=False, encoding="utf-8-sig")

    print("\n=== [多头增强回测 top_k=50：gross vs net_20bps] ===")
    show_lo = [
        "model", "preset", "final_nav", "ann_ret", "bench_ann_ret",
        "excess_ann_ret", "sharpe", "max_dd", "info_ratio",
        "avg_monthly_turnover", "blocked_buys", "blocked_sells",
    ]
    print(lo_all[lo_all["preset"].isin(["gross", "net_20bps"])][show_lo].to_string(index=False))

    # 敏感性检验：top_k=30 & backfill_on_limit_up=True
    sens_rows = []
    for mlabel, pcol in [
        ("ew_tier1", "pred_ew_tier1"),
        ("elasticnet", "pred_elasticnet"),
        ("ridge", "pred_ridge"),
        ("lgbm", "pred_lgbm"),
        ("ml_ensemble", "pred_ml_ensemble"),
    ]:
        _, m30 = run_monthly_backtest(
            pred_df, daily_df, bench_df, score_col=pcol, top_k=30,
            cost_buy=0.0005, cost_sell=0.0015, backfill_on_limit_up=False,
        )
        m30.update({"model": mlabel, "setting": "top30_cash_net20"})
        sens_rows.append(m30)

        _, mbf = run_monthly_backtest(
            pred_df, daily_df, bench_df, score_col=pcol, top_k=50,
            cost_buy=0.0005, cost_sell=0.0015, backfill_on_limit_up=True,
        )
        mbf.update({"model": mlabel, "setting": "top50_backfill_net20"})
        sens_rows.append(mbf)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(REPORTS_DIR / "backtest_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 2. 多空组合 10 组扣费回测
    logger.info("=== [2/4] 全模型 10 组多空组合（G10 - G1）月频扣费回测 ===")
    ls_rows = []
    for mlabel, pcol in MODELS:
        for pname, (cb, cs) in COST_PRESETS.items():
            ls_df, m = run_long_short_monthly_backtest(
                pred_df, score_col=pcol, n_groups=10, cost_buy=cb, cost_sell=cs, ret_col="ret_next_cc"
            )
            m.update({"model": mlabel, "preset": pname, "cost_buy": cb, "cost_sell": cs})
            ls_rows.append(m)
            if pname in ("gross", "net_20bps"):
                save_parquet(ls_df, nav_dir / f"ls_{mlabel}_{pname}.parquet")

    ls_all = pd.DataFrame(ls_rows)
    ls_all.to_csv(REPORTS_DIR / "backtest_long_short_10g.csv", index=False, encoding="utf-8-sig")
    print("\n=== [10 组多空月频回测：gross vs net_20bps] ===")
    print(
        ls_all[ls_all["preset"].isin(["gross", "net_20bps"])][
            ["model", "preset", "final_nav", "ann_ret", "ann_vol", "sharpe", "max_dd", "avg_monthly_to_total", "win_rate"]
        ].to_string(index=False)
    )

    # 3. 2021-2026 分年度四大类因子 RankIC 演化（精准归因 2025 衰减 & 2026 修复）
    logger.info("=== [3/4] 2021-2026 分年度四大类因子 RankIC 演化归因 ===")
    ev_oos = tradable_df[
        (tradable_df["label_month"] >= "2021-01") & (tradable_df["label_month"] <= "2026-12")
    ].dropna(subset=["ret_next_cc"]).copy()
    ev_oos["label_year"] = ev_oos["label_month"].str[:4]

    f_yr_rows = []
    for yr, grp in ev_oos.groupby("label_year", sort=True):
        for gname, flist in FACTOR_GROUPS.items():
            ic_signed = []
            ic_abs = []
            for f in flist:
                ics = compute_monthly_rank_ic(grp, f, ret_col="ret_next_cc", group_col="signal_month")
                if not ics.empty:
                    ic_signed.append(float(ics.mean()))
                    ic_abs.append(abs(float(ics.mean())))
            f_yr_rows.append(
                {
                    "year": yr,
                    "group": gname,
                    "mean_abs_ic": float(np.mean(ic_abs)) if ic_abs else np.nan,
                    "mean_signed_ic": float(np.mean(ic_signed)) if ic_signed else np.nan,
                }
            )
    fg_yr_df = pd.DataFrame(f_yr_rows)
    fg_yr_df.to_csv(REPORTS_DIR / "factor_group_yearly_ic.csv", index=False, encoding="utf-8-sig")

    print("\n=== [2021-2026 分年度 net_20bps 超额收益（top_k=50）] ===")
    piv_ex = yearly_all.pivot(index="year", columns="model", values="excess_ret")
    print((piv_ex * 100).round(2).to_string())

    # 4. 精确样本外 TreeSHAP 分析（基于 lgbm_rank_oos_shap.parquet）
    logger.info("=== [4/4] 精确样本外 TreeSHAP 全局、方向性、分年度稳定性与非线性依赖分析 ===")
    gmap = _factor_group_map()
    feat_cols = [c for c in STOCK_FACTORS if c in shap_df.columns]
    assert not shap_df[feat_cols].isna().any().any(), "SHAP 矩阵存在 NaN！"

    # 与特征值对齐计算 SHAP 方向性 spearman(feature_val, shap_val)
    aligned = shap_df[["signal_month", "label_month", "code"] + feat_cols].merge(
        ml_df[["signal_month", "code"] + feat_cols],
        on=["signal_month", "code"],
        suffixes=("_shap", "_val"),
        how="inner",
    )

    global_rows = []
    for f in feat_cols:
        sv = shap_df[f].to_numpy(dtype=float)
        mean_abs = float(np.mean(np.abs(sv)))
        corr_dir, _ = stats.spearmanr(
            aligned[f"{f}_val"].to_numpy(dtype=float),
            aligned[f"{f}_shap"].to_numpy(dtype=float),
        )
        global_rows.append(
            {
                "factor": f,
                "group": gmap.get(f, "other"),
                "mean_abs_shap": mean_abs,
                "dir_spearman": float(corr_dir),
            }
        )
    shap_global = pd.DataFrame(global_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_global["share_pct"] = shap_global["mean_abs_shap"] / shap_global["mean_abs_shap"].sum() * 100.0
    shap_global.to_csv(REPORTS_DIR / "shap_global_importance.csv", index=False, encoding="utf-8-sig")

    # 四大类 SHAP 贡献占比
    group_shap_share = (
        shap_global.groupby("group")["share_pct"].sum().sort_values(ascending=False).to_dict()
    )

    # 分年度 SHAP 重要度与排名
    shap_df["label_year"] = shap_df["label_month"].str[:4]
    yr_list = sorted(shap_df["label_year"].unique().tolist())
    yr_imp_dict = {}
    yr_rank_dict = {}
    yr_rows = []
    for yr in yr_list:
        sub = shap_df[shap_df["label_year"] == yr]
        vals = {f: float(np.mean(np.abs(sub[f].to_numpy(dtype=float)))) for f in feat_cols}
        yr_imp_dict[yr] = vals
        s_ser = pd.Series(vals)
        ranks = s_ser.rank(ascending=False, method="average")
        yr_rank_dict[yr] = ranks
        for f in feat_cols:
            yr_rows.append({"year": yr, "factor": f, "mean_abs_shap": vals[f], "rank": float(ranks[f])})
    shap_yearly_df = pd.DataFrame(yr_rows)
    shap_yearly_df.to_csv(REPORTS_DIR / "shap_yearly_importance.csv", index=False, encoding="utf-8-sig")

    # 6x6 年度排名稳定性矩阵（Spearman）
    stab_mat = pd.DataFrame(index=yr_list, columns=yr_list, dtype=float)
    adj_corrs = []
    for i, y1 in enumerate(yr_list):
        for j, y2 in enumerate(yr_list):
            c, _ = stats.spearmanr(yr_rank_dict[y1].loc[feat_cols], yr_rank_dict[y2].loc[feat_cols])
            stab_mat.loc[y1, y2] = float(c)
            if j == i + 1:
                adj_corrs.append(float(c))
    stab_mat.to_csv(REPORTS_DIR / "shap_stability_matrix.csv", encoding="utf-8-sig")
    avg_adj_stab = float(np.mean(adj_corrs)) if adj_corrs else np.nan

    # Top 4 核心因子 10 分位非线性 SHAP 边际依赖曲线数据
    top4_factors = shap_global["factor"].head(4).tolist()
    dep_rows = []
    for f in top4_factors:
        tmp = pd.DataFrame(
            {"val": aligned[f"{f}_val"].to_numpy(dtype=float), "shap": aligned[f"{f}_shap"].to_numpy(dtype=float)}
        )
        tmp["bin"] = pd.qcut(tmp["val"].rank(method="first"), q=10, labels=False) + 1
        b_agg = tmp.groupby("bin").agg(
            val_mean=("val", "mean"),
            shap_mean=("shap", "mean"),
            shap_std=("shap", "std"),
            n=("shap", "count"),
        ).reset_index()
        b_agg.insert(0, "factor", f)
        dep_rows.append(b_agg)
    dep_df = pd.concat(dep_rows, ignore_index=True)
    dep_df.to_csv(REPORTS_DIR / "shap_dependence_bins.csv", index=False, encoding="utf-8-sig")

    print("\n=== [SHAP 全局 Top 10 因子与方向一致性] ===")
    print(shap_global.head(10).to_string(index=False))
    print("\n=== [四大类 SHAP 贡献占比 (%)] ===")
    print(json.dumps({k: round(v, 2) for k, v in group_shap_share.items()}, ensure_ascii=False))
    print(f"\n=== [SHAP 分年度排名稳定性：相邻年平均 Spearman = {avg_adj_stab:.4f}] ===")
    print(stab_mat.round(3).to_string())

    # 汇总 JSON
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "max_abs_daily_ret_sanity": round(max_abs_daily_ret, 5),
        "long_only_top50_net20": lo_all[lo_all["preset"] == "net_20bps"][show_lo].to_dict(orient="records"),
        "long_only_top50_gross": lo_all[lo_all["preset"] == "gross"][show_lo].to_dict(orient="records"),
        "long_short_10g_net20": ls_all[ls_all["preset"] == "net_20bps"].to_dict(orient="records"),
        "long_short_10g_gross": ls_all[ls_all["preset"] == "gross"].to_dict(orient="records"),
        "shap_top10": shap_global.head(10).to_dict(orient="records"),
        "shap_group_share_pct": {k: round(v, 2) for k, v in group_shap_share.items()},
        "shap_adj_year_rank_corr_mean": round(avg_adj_stab, 4),
        "shap_top4_dep_factors": top4_factors,
    }
    (REPORTS_DIR / "phase5_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"=== Phase 5 全部完成，max_abs_daily_ret={max_abs_daily_ret:.4f}, 耗时 {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
