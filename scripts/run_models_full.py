"""Phase 4 全量 5 模型族 Walk-Forward 训练、宏观条件交互与滚动窗口消融实验脚本。"""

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
from src.cv_models import run_walk_forward_models
from src.evaluate import compute_monthly_rank_ic, evaluate_single_factor
from src.utils import get_logger, load_parquet, save_parquet

logger = get_logger("run_models_full")


def _yearly_ic_table(pred_df: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    """按 label_month 所属年份统计各模型 RankIC 均值。"""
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
    logger.info(
        f"加载全量 ML 面板: shape={ml_df.shape}, "
        f"months={ml_df['signal_month'].min()} -> {ml_df['signal_month'].max()}"
    )

    cv_exp_cfg = {
        "min_train_months": 23,
        "val_months": 11,
        "step_months": 12,
        "gap_months": 1,
        "window_type": "expanding",
    }

    # 1. 主实验：5 大模型族 Expanding Walk-Forward（21 股票特征，目标 excess_ret_next_cc）
    logger.info("=== [1/3] 主实验：Expanding Walk-Forward（5 大模型族，21 股票特征） ===")
    pred_main, summary_main, fold_logs_main, shap_main = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="excess_ret_next_cc",
        models=("ols", "ridge", "elasticnet", "lgbm", "mlp"),
        cv_cfg=cv_exp_cfg,
        return_shap=True,
    )
    save_parquet(pred_main, proc_dir / "oos_preds_main.parquet")
    save_parquet(shap_main, proc_dir / "lgbm_oos_shap.parquet")
    summary_main.to_csv(REPORTS_DIR / "model_comparison_main.csv", index=False, encoding="utf-8-sig")

    # 保存各模型 10 组分层月度收益明细
    q_dir = REPORTS_DIR / "quantiles"
    q_dir.mkdir(parents=True, exist_ok=True)
    for mname in ("ols", "ridge", "elasticnet", "lgbm", "mlp"):
        ev = evaluate_single_factor(pred_main, f"pred_{mname}", ret_col="y_true", n_groups=10)
        ev["quantile_df"].to_csv(q_dir / f"quantile_10g_{mname}.csv", index=False, encoding="utf-8-sig")

    print("\n=== [主实验 5 模型 Expanding OOS 汇总（2021-2026）] ===")
    print(summary_main.to_string(index=False))

    # 2. 消融实验 A：宏观条件变量对比
    logger.info("=== [2/3] 消融实验 A：宏观条件变量（Ridge 交互 / LGBM 拼接 / MLP 拼接） ===")
    pred_ridge_m, sum_ridge_m, _ = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="excess_ret_next_cc",
        models=("ridge",),
        cv_cfg=cv_exp_cfg,
        macro_cols=MACRO_FACTORS,
        add_macro_interactions=True,
        return_shap=False,
    )
    pred_nl_m, sum_nl_m, _, shap_macro = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="excess_ret_next_cc",
        models=("lgbm", "mlp"),
        cv_cfg=cv_exp_cfg,
        macro_cols=MACRO_FACTORS,
        add_macro_interactions=False,
        return_shap=True,
    )
    pred_macro = pred_ridge_m.rename(columns={"pred_ridge": "pred_ridge_macro"}).merge(
        pred_nl_m[["signal_month", "code", "pred_lgbm", "pred_mlp"]].rename(
            columns={"pred_lgbm": "pred_lgbm_macro", "pred_mlp": "pred_mlp_macro"}
        ),
        on=["signal_month", "code"],
        how="inner",
    )
    save_parquet(pred_macro, proc_dir / "oos_preds_macro.parquet")
    save_parquet(shap_macro, proc_dir / "lgbm_macro_oos_shap.parquet")

    ablation_rows = []
    for base_m, macro_row in [
        ("ridge", sum_ridge_m.iloc[0]),
        ("lgbm", sum_nl_m[sum_nl_m["model"] == "lgbm"].iloc[0]),
        ("mlp", sum_nl_m[sum_nl_m["model"] == "mlp"].iloc[0]),
    ]:
        base_row = summary_main[summary_main["model"] == base_m].iloc[0]
        ablation_rows.append({"model": base_m, "feature_set": "stock_21", **base_row.drop("model").to_dict()})
        ablation_rows.append(
            {
                "model": base_m,
                "feature_set": "stock_21+macro_inter" if base_m == "ridge" else "stock_21+macro_4",
                **macro_row.drop("model").to_dict(),
            }
        )
    macro_ablation_df = pd.DataFrame(ablation_rows)
    macro_ablation_df.to_csv(REPORTS_DIR / "macro_ablation_comparison.csv", index=False, encoding="utf-8-sig")
    print("\n=== [消融 A：宏观条件变量对比] ===")
    print(
        macro_ablation_df[
            ["model", "feature_set", "r2_oos_zero", "ic_mean", "icir_ann", "nw_t_stat", "ls_ann_ret", "top10_monthly_excess"]
        ].to_string(index=False)
    )

    # 3. 消融实验 B：Expanding vs Rolling-36m 窗口对比
    logger.info("=== [3/3] 消融实验 B：Expanding vs Rolling-36m ===")
    cv_roll_cfg = {
        **cv_exp_cfg,
        "window_type": "rolling",
        "rolling_train_months": 36,
    }
    pred_roll, sum_roll, _ = run_walk_forward_models(
        ml_df,
        feature_cols=STOCK_FACTORS,
        target_col="excess_ret_next_cc",
        models=("ridge", "lgbm"),
        cv_cfg=cv_roll_cfg,
        return_shap=False,
    )
    save_parquet(pred_roll, proc_dir / "oos_preds_rolling.parquet")

    win_rows = []
    for mname in ("ridge", "lgbm"):
        b = summary_main[summary_main["model"] == mname].iloc[0]
        r = sum_roll[sum_roll["model"] == mname].iloc[0]
        win_rows.append({"model": mname, "window": "expanding", **b.drop("model").to_dict()})
        win_rows.append({"model": mname, "window": "rolling_36m", **r.drop("model").to_dict()})
    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(REPORTS_DIR / "window_ablation_comparison.csv", index=False, encoding="utf-8-sig")
    print("\n=== [消融 B：Expanding vs Rolling-36m] ===")
    print(
        win_df[
            ["model", "window", "r2_oos_zero", "ic_mean", "icir_ann", "nw_t_stat", "ls_ann_ret", "top10_monthly_excess"]
        ].to_string(index=False)
    )

    # 分年度 RankIC 预览（2021-2026）
    yearly_ic = _yearly_ic_table(
        pred_main, ["pred_ols", "pred_ridge", "pred_elasticnet", "pred_lgbm", "pred_mlp"]
    )
    yearly_ic.to_csv(REPORTS_DIR / "yearly_rank_ic_preview.csv", index=False, encoding="utf-8-sig")
    print("\n=== [分年度 OOS RankIC 预览（按 label_month 年份）] ===")
    print(yearly_ic.to_string(index=False))

    summary_json = {
        "elapsed_sec": round(time.time() - t0, 1),
        "oos_signal_range": f"{pred_main['signal_month'].min()} -> {pred_main['signal_month'].max()}",
        "oos_label_range": f"{pred_main['label_month'].min()} -> {pred_main['label_month'].max()}",
        "oos_n_months": int(pred_main["signal_month"].nunique()),
        "oos_n_obs": int(len(pred_main)),
        "shap_shape": list(shap_main.shape),
        "folds": fold_logs_main,
        "main_results": summary_main.to_dict(orient="records"),
        "macro_ablation": macro_ablation_df.to_dict(orient="records"),
        "window_ablation": win_df.to_dict(orient="records"),
        "yearly_rank_ic": yearly_ic.to_dict(orient="records"),
    }
    (REPORTS_DIR / "phase4_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"=== Phase 4 全部完成，总耗时 {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
