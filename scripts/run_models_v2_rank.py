"""Phase 4b 升级实验：修复 ElasticNet、截面秩目标 y_cs_rank + Val-IC 选参、EW_Tier1 无参基线、ML_Ensemble 与消融对比。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    MACRO_FACTORS,
    REPORTS_DIR,
    STOCK_FACTORS,
    get_processed_dir,
)
from src.cv_models import add_cs_rank_target, run_walk_forward_models
from src.evaluate import calc_oos_r2, compute_monthly_rank_ic, evaluate_single_factor
from src.utils import get_logger, load_parquet, save_parquet

logger = get_logger("run_models_v2_rank")


def _monthly_zscore(df: pd.DataFrame, col: str) -> pd.Series:
    out = pd.Series(0.0, index=df.index, dtype=float)
    for _, idx in df.groupby("signal_month", sort=False).groups.items():
        v = df.loc[idx, col].to_numpy(dtype=float)
        sd = float(np.nanstd(v, ddof=1))
        if sd > 1e-12:
            out.loc[idx] = (v - float(np.nanmean(v))) / sd
    return out


def _eval_pred_col(pred_df: pd.DataFrame, pcol: str, label: str, target_col: str = "y_target") -> dict:
    r2_info = calc_oos_r2(pred_df[target_col], pred_df[pcol]) if target_col in pred_df.columns else {"r2_oos_zero": np.nan, "r2_oos_demean": np.nan, "n_obs": len(pred_df)}
    ev = evaluate_single_factor(pred_df, pcol, ret_col="y_true", n_groups=10)
    q_df = ev["quantile_df"]
    top10_ex = float(q_df["G10"].mean()) if (not q_df.empty and "G10" in q_df.columns) else np.nan
    return {
        "model": label,
        "n_obs": int(len(pred_df)),
        "n_months": int(ev["n_months"]),
        "r2_oos_zero": r2_info["r2_oos_zero"],
        "r2_oos_demean": r2_info["r2_oos_demean"],
        "ic_mean": ev["ic_mean"],
        "icir": ev["icir"],
        "icir_ann": ev["icir_ann"],
        "nw_t_stat": ev["nw_t_stat"],
        "ic_win_rate_pos": ev["ic_win_rate_pos"],
        "ls_ann_ret": ev["ls_ann_ret"],
        "ls_sharpe": ev["ls_sharpe"],
        "monotonicity": ev["monotonicity"],
        "top10_monthly_excess": top10_ex,
    }


def _yearly_ic_table(pred_df: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    df = pred_df.copy()
    df["label_year"] = df["label_month"].str[:4]
    rows = []
    for yr, grp in df.groupby("label_year", sort=True):
        row = {"year": yr, "n_months": int(grp["signal_month"].nunique())}
        for mc in model_cols:
            if mc in grp.columns:
                ics = compute_monthly_rank_ic(grp, mc, ret_col="y_true", group_col="signal_month")
                row[mc] = float(ics.mean()) if not ics.empty else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    proc_dir = get_processed_dir("full")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ml_df = load_parquet(proc_dir / "panel_ml_ready.parquet")
    # 构造严格单月无泄漏截面秩标签 y_cs_rank（仅用于训练/验证拟合，评估仍用真实 excess_ret_next_cc）
    ml_df = add_cs_rank_target(ml_df, ret_col="excess_ret_next_cc", out_col="y_cs_rank")

    cv_exp_cfg = {
        "min_train_months": 23,
        "val_months": 11,
        "step_months": 12,
        "gap_months": 1,
        "window_type": "expanding",
    }

    # 1. 修复 Phase 4a 原始超额收益目标下的 ElasticNet（仅更新 elasticnet，不动其余 4 个模型）
    logger.info("=== [1/4] 修复 Phase 4a ElasticNet（小 alpha 网格，确保 72 个月全部非退化） ===")
    pred_enet_fix, sum_enet_fix, logs_enet_fix = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="excess_ret_next_cc",
        eval_ret_col="excess_ret_next_cc",
        models=("elasticnet",),
        cv_cfg=cv_exp_cfg,
        val_metric="mse",
        target_scale="raw",
    )
    print("\n[ElasticNet 修复后指标（原始收益目标）]")
    print(sum_enet_fix.to_string(index=False))
    for fl in logs_enet_fix:
        print(f"  Fold {fl['fold_id']}: {fl['models']['elasticnet']}")

    main_pred_path = proc_dir / "oos_preds_main.parquet"
    if main_pred_path.exists():
        main_pred_df = load_parquet(main_pred_path)
        main_pred_df = main_pred_df.drop(columns=["pred_elasticnet"], errors="ignore").merge(
            pred_enet_fix[["signal_month", "code", "pred_elasticnet"]],
            on=["signal_month", "code"],
            how="left",
        )
        save_parquet(main_pred_df, main_pred_path)

    main_csv_path = REPORTS_DIR / "model_comparison_main.csv"
    if main_csv_path.exists():
        main_csv = pd.read_csv(main_csv_path)
        main_csv = main_csv[main_csv["model"] != "elasticnet"]
        main_csv = pd.concat([main_csv, sum_enet_fix], ignore_index=True)
        order = ["ols", "ridge", "elasticnet", "lgbm", "mlp"]
        main_csv["_ord"] = main_csv["model"].apply(lambda x: order.index(x) if x in order else 99)
        main_csv = main_csv.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
        main_csv.to_csv(main_csv_path, index=False, encoding="utf-8-sig")

    # 2. 核心升级实验：y_cs_rank 截面秩目标 + Val-IC 选参（5 大模型族）
    logger.info("=== [2/4] 核心升级：y_cs_rank 截面秩目标 + Val-IC 选参（5 大模型族） ===")
    pred_rank, sum_rank, fold_logs_rank, shap_rank = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="y_cs_rank",
        eval_ret_col="excess_ret_next_cc",
        models=("ols", "ridge", "elasticnet", "lgbm", "mlp"),
        cv_cfg=cv_exp_cfg,
        return_shap=True,
        val_metric="rank_ic",
        target_scale="rank",
    )

    # 添加无参论文第一梯队先验基准 EW_Tier1（零拟合参数！）
    ew_src = ml_df[["signal_month", "code", "idiovol", "std_turn", "volatility", "turn", "maxret", "ep"]].copy()
    ew_src["pred_ew_tier1"] = (
        -ew_src["idiovol"] - ew_src["std_turn"] - ew_src["volatility"]
        - ew_src["turn"] - ew_src["maxret"] + ew_src["ep"]
    ) / 6.0
    pred_rank = pred_rank.merge(
        ew_src[["signal_month", "code", "pred_ew_tier1"]],
        on=["signal_month", "code"],
        how="left",
    )

    # 添加集成模型 ML_Ensemble（Ridge + LGBM + MLP 月度截面 z-score 等权合成）
    z_r = _monthly_zscore(pred_rank, "pred_ridge")
    z_l = _monthly_zscore(pred_rank, "pred_lgbm")
    z_m = _monthly_zscore(pred_rank, "pred_mlp")
    pred_rank["pred_ml_ensemble"] = 0.34 * z_r + 0.33 * z_l + 0.33 * z_m

    save_parquet(pred_rank, proc_dir / "oos_preds_rank.parquet")
    save_parquet(shap_rank, proc_dir / "lgbm_rank_oos_shap.parquet")

    # 保存 10 组分层月度收益
    q_dir = REPORTS_DIR / "quantiles_rank"
    q_dir.mkdir(parents=True, exist_ok=True)
    all_rank_models = [
        ("pred_ew_tier1", "ew_tier1"),
        ("pred_ols", "ols"),
        ("pred_ridge", "ridge"),
        ("pred_elasticnet", "elasticnet"),
        ("pred_lgbm", "lgbm"),
        ("pred_mlp", "mlp"),
        ("pred_ml_ensemble", "ml_ensemble"),
    ]
    rank_rows = []
    for pcol, mlabel in all_rank_models:
        ev = evaluate_single_factor(pred_rank, pcol, ret_col="y_true", n_groups=10)
        ev["quantile_df"].to_csv(q_dir / f"quantile_10g_{mlabel}.csv", index=False, encoding="utf-8-sig")
        rank_rows.append(_eval_pred_col(pred_rank, pcol, mlabel, target_col="y_target"))

    comp_rank_df = pd.DataFrame(rank_rows)
    comp_rank_df.to_csv(REPORTS_DIR / "model_comparison_rank.csv", index=False, encoding="utf-8-sig")
    print("\n=== [Phase 4b：截面秩目标 + Val-IC 选参 + 基线对比（2021-2026，真实超额收益评估）] ===")
    print(comp_rank_df.to_string(index=False))

    # 3. 受控消融（基于 y_cs_rank）：宏观 4 变量 & 24m 指数衰减权重
    logger.info("=== [3/4] 受控消融：宏观拼接 & 24 个月半衰期指数衰减样本权重 ===")
    _, sum_macro_r, _ = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="y_cs_rank",
        eval_ret_col="excess_ret_next_cc",
        models=("lgbm", "mlp"),
        cv_cfg=cv_exp_cfg,
        macro_cols=MACRO_FACTORS,
        add_macro_interactions=False,
        val_metric="rank_ic",
        target_scale="rank",
    )
    _, sum_decay_r, _ = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="y_cs_rank",
        eval_ret_col="excess_ret_next_cc",
        models=("ridge", "lgbm"),
        cv_cfg=cv_exp_cfg,
        val_metric="rank_ic",
        target_scale="rank",
        half_life_months=24.0,
    )

    ab_rows = []
    for mname in ("lgbm", "mlp"):
        b = comp_rank_df[comp_rank_df["model"] == mname].iloc[0]
        m = sum_macro_r[sum_macro_r["model"] == mname].iloc[0]
        ab_rows.append({"experiment": "macro", "model": mname, "variant": "stock_21", **b.drop("model").to_dict()})
        ab_rows.append({"experiment": "macro", "model": mname, "variant": "stock_21+macro_4", **m.drop("model").to_dict()})
    for mname in ("ridge", "lgbm"):
        b = comp_rank_df[comp_rank_df["model"] == mname].iloc[0]
        d = sum_decay_r[sum_decay_r["model"] == mname].iloc[0]
        ab_rows.append({"experiment": "time_decay", "model": mname, "variant": "uniform_weight", **b.drop("model").to_dict()})
        ab_rows.append({"experiment": "time_decay", "model": mname, "variant": "half_life_24m", **d.drop("model").to_dict()})

    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(REPORTS_DIR / "ablation_rank_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== [Phase 4b 消融汇总（y_cs_rank）] ===")
    print(
        ab_df[
            ["experiment", "model", "variant", "ic_mean", "icir_ann", "nw_t_stat", "ic_win_rate_pos", "ls_ann_ret", "top10_monthly_excess"]
        ].to_string(index=False)
    )

    # 4. 分年度 2021-2026 RankIC 对比表
    logger.info("=== [4/4] 输出分年度 2021-2026 RankIC 与 Phase 4b 汇总 ===")
    yearly_ic_v2 = _yearly_ic_table(pred_rank, [c for c, _ in all_rank_models])
    yearly_ic_v2.to_csv(REPORTS_DIR / "yearly_rank_ic_v2.csv", index=False, encoding="utf-8-sig")
    print("\n=== [分年度 OOS RankIC（Phase 4b，按 label_month 年份）] ===")
    print(yearly_ic_v2.to_string(index=False))

    summary_json = {
        "elapsed_sec": round(time.time() - t0, 1),
        "oos_signal_range": f"{pred_rank['signal_month'].min()} -> {pred_rank['signal_month'].max()}",
        "oos_label_range": f"{pred_rank['label_month'].min()} -> {pred_rank['label_month'].max()}",
        "oos_n_months": int(pred_rank["signal_month"].nunique()),
        "oos_n_obs": int(len(pred_rank)),
        "elasticnet_raw_fixed": sum_enet_fix.to_dict(orient="records"),
        "rank_target_results": comp_rank_df.to_dict(orient="records"),
        "ablations": ab_df.to_dict(orient="records"),
        "yearly_rank_ic_v2": yearly_ic_v2.to_dict(orient="records"),
        "folds_rank": fold_logs_rank,
        "shap_rank_shape": list(shap_rank.shape),
    }
    (REPORTS_DIR / "phase4b_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"=== Phase 4b 全部完成，总耗时 {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
