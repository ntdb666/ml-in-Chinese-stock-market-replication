"""Phase 6 出版级图表生成脚本：生成 8 张 300 DPI 机构量化风格中英文图表至 reports/figures/。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import FACTOR_GROUPS, FIGURES_DIR, REPORTS_DIR, STOCK_FACTORS, get_processed_dir

# 统一机构量化视觉规范
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linewidth"] = 0.6

PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "red": "#C0392B",
    "amber": "#D97706",
    "slate": "#475569",
    "purple": "#6D28D9",
    "blue": "#2563EB",
    "gray": "#94A3B8",
}

MODEL_LABELS = {
    "ew_tier1": "EW_Tier1 (无参先验)",
    "ols": "OLS",
    "ridge": "Ridge",
    "elasticnet": "ElasticNet",
    "lgbm": "LightGBM",
    "mlp": "MLP (3种子)",
    "ml_ensemble": "ML_Ensemble",
}

GROUP_LABELS = {
    "liquidity": "流动性与换手 (7)",
    "momentum_reversal": "动量、反转与情绪 (5)",
    "risk_volatility": "风险与波动率 (3)",
    "valuation_fundamental": "估值、规模与基本面 (6)",
}


def _clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)


def _sig_stars(nw_t: float) -> str:
    at = abs(float(nw_t))
    if at >= 2.576:
        return "***"
    if at >= 1.96:
        return "**"
    if at >= 1.645:
        return "*"
    return ""


def _save(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out.name}")


def plot_01_single_factor_ic() -> None:
    raw = pd.read_csv(REPORTS_DIR / "single_factor_raw_10g.csv").set_index("factor")
    neut = pd.read_csv(REPORTS_DIR / "single_factor_neut_10g.csv").set_index("factor")

    order = neut["ic_mean"].abs().sort_values(ascending=True).index.tolist()
    y = np.arange(len(order))
    h = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    ax.barh(y + h / 2, raw.loc[order, "ic_mean"], height=h, color=PALETTE["gray"], alpha=0.85, label="原始口径 (Raw)")
    ax.barh(y - h / 2, neut.loc[order, "ic_mean"], height=h, color=PALETTE["navy"], alpha=0.92, label="行业+市值中性化")
    ax.axvline(0, color="#334155", linewidth=1.0)

    for i, f in enumerate(order):
        val = float(neut.loc[f, "ic_mean"])
        stars = _sig_stars(neut.loc[f, "nw_t_stat"])
        tval = float(neut.loc[f, "nw_t_stat"])
        if val >= 0:
            ax.text(val + 0.002, y[i] - h / 2, f"{val:+.3f}{stars} (t={tval:+.1f})", va="center", ha="left", fontsize=7.5, color="#1E293B")
        else:
            ax.text(val - 0.002, y[i] - h / 2, f"{val:+.3f}{stars} (t={tval:+.1f})", va="center", ha="right", fontsize=7.5, color="#1E293B")

    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=9)
    ax.set_xlim(-0.118, 0.108)
    ax.set_xlabel("月均横截面 Spearman RankIC（2018-01 ~ 2026-11，共 107 个月）", fontsize=10)
    ax.set_title("图 1：21 个股票因子单因子 RankIC 对比（原始 vs 行业+市值中性化）", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)
    _clean_ax(ax, grid_axis="x")
    fig.text(0.01, -0.01, "注：显著性基于 Newey-West HAC 调整 t 值（maxlags=3），*** p<0.01, ** p<0.05, * p<0.10。", fontsize=8, color="#64748B")
    _save(fig, "01_single_factor_ic_raw_vs_neut.png")


def plot_02_factor_decay_dumbbell() -> None:
    df = pd.read_csv(REPORTS_DIR / "single_factor_decay_1820_vs_2126.csv").copy()
    df["delta_signed"] = df["neut_ic_2126"] - df["neut_ic_1820"]
    df = df.sort_values("delta_signed", ascending=True).reset_index(drop=True)

    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    ax.axvline(0, color="#334155", linewidth=1.0, linestyle=":")

    for i, row in df.iterrows():
        x0 = float(row["neut_ic_1820"])
        x1 = float(row["neut_ic_2126"])
        # 按中性化 |IC| 变化着色：衰减红，增强/维持绿
        c = PALETTE["teal"] if abs(x1) >= abs(x0) else PALETTE["red"]
        ax.plot([x0, x1], [y[i], y[i]], color=c, linewidth=2.2, alpha=0.8, zorder=2)

    ax.scatter(df["neut_ic_1820"], y, s=55, color=PALETTE["amber"], edgecolor="white", linewidth=0.7, zorder=3, label="2018-2020（核心资产抱团期）")
    ax.scatter(df["neut_ic_2126"], y, s=62, color=PALETTE["navy"], edgecolor="white", linewidth=0.7, zorder=4, label="2021-2026（小盘价值/低波切换期）")

    ax.set_yticks(y)
    ax.set_yticklabels(df["factor"], fontsize=9)
    ax.set_xlabel("行业+市值中性化月均 RankIC", fontsize=10)
    ax.set_title("图 2：A 股结构性风格切换——2018-2020 vs 2021-2026 因子 RankIC 迁移", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)
    _clean_ax(ax, grid_axis="x")
    fig.text(0.01, -0.01, "注：绿色连线代表 |RankIC| 增强（如低波/换手/价值）；红色连线代表 |RankIC| 衰减（如 roe/nincr/mom6m/mom12m）。", fontsize=8, color="#64748B")
    _save(fig, "02_factor_decay_1820_vs_2126.png")


def plot_03_factor_corr_heatmap() -> None:
    corr = pd.read_csv(REPORTS_DIR / "factor_corr_matrix.csv", index_col=0)
    ordered = [f for g in ("liquidity", "momentum_reversal", "risk_volatility", "valuation_fundamental") for f in FACTOR_GROUPS[g]]
    c = corr.loc[ordered, ordered].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10.5, 9.0))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(ordered)))
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_xticklabels(ordered, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(ordered, fontsize=8.5)

    for i in range(len(ordered)):
        for j in range(len(ordered)):
            val = c[i, j]
            txt_c = "white" if abs(val) > 0.58 else "#1E293B"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.2, color=txt_c)

    # 大类分隔线
    bounds = [0, 7, 12, 15, 21]
    for b in bounds[1:-1]:
        ax.axhline(b - 0.5, color="white", linewidth=2.2)
        ax.axvline(b - 0.5, color="white", linewidth=2.2)
    for idx in range(len(bounds) - 1):
        s, e = bounds[idx], bounds[idx + 1]
        rect = patches.Rectangle((s - 0.5, s - 0.5), e - s, e - s, linewidth=1.6, edgecolor="#0F172A", facecolor="none")
        ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("平均月度横截面 Spearman 相关系数", fontsize=9.5)
    ax.set_title("图 3：21 个股票因子平均横截面相关性矩阵（按四大类分组）", fontsize=12.5, fontweight="bold", pad=12)
    _save(fig, "03_factor_corr_heatmap.png")


def plot_04_model_target_ablation() -> None:
    m_raw = pd.read_csv(REPORTS_DIR / "model_comparison_main.csv").set_index("model")
    m_rank = pd.read_csv(REPORTS_DIR / "model_comparison_rank.csv").set_index("model")
    ab = pd.read_csv(REPORTS_DIR / "ablation_rank_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # 左：Phase 4a vs Phase 4b
    models_5 = ["ols", "ridge", "elasticnet", "lgbm", "mlp"]
    x = np.arange(len(models_5))
    w = 0.34
    v_raw = [float(m_raw.loc[m, "ic_mean"]) for m in models_5]
    v_rank = [float(m_rank.loc[m, "ic_mean"]) for m in models_5]

    ax1.bar(x - w / 2, v_raw, width=w, color=PALETTE["gray"], label="Phase 4a：原始超额收益 MSE")
    bars_r = ax1.bar(x + w / 2, v_rank, width=w, color=PALETTE["navy"], label="Phase 4b：截面秩 y_cs_rank + Val-IC")
    ax1.axhline(float(m_rank.loc["ew_tier1", "ic_mean"]), color=PALETTE["amber"], linestyle="--", linewidth=1.6, label=f"EW_Tier1 无参先验 ({m_rank.loc['ew_tier1', 'ic_mean']:.3f})")
    ax1.axhline(0, color="#334155", linewidth=0.8)

    for i, b in enumerate(bars_r):
        ax1.text(b.get_x() + b.get_width() / 2, v_rank[i] + 0.002, f"{v_rank[i]:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])
    for i, val in enumerate(v_raw):
        ax1.text(x[i] - w / 2, max(val, 0) + 0.002, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, color="#475569")

    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models_5], fontsize=9.5)
    ax1.set_ylim(-0.008, 0.116)
    ax1.set_ylabel("样本外月均 RankIC（2021-2026，72 个月）", fontsize=10)
    ax1.set_title("(a) 目标工程飞跃：原始收益 MSE vs 截面秩排序", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    _clean_ax(ax1)

    # 右：受控消融（宏观 + 24m 指数衰减权重）
    pairs = [
        ("LGBM\n+ 宏观4变量", "macro", "lgbm", "stock_21", "stock_21+macro_4"),
        ("MLP\n+ 宏观4变量", "macro", "mlp", "stock_21", "stock_21+macro_4"),
        ("Ridge\n半衰期24m", "time_decay", "ridge", "uniform_weight", "half_life_24m"),
        ("LGBM\n半衰期24m", "time_decay", "lgbm", "uniform_weight", "half_life_24m"),
    ]
    labels_ab, base_v, var_v = [], [], []
    for lbl, exp, mdl, v0, v1 in pairs:
        labels_ab.append(lbl)
        base_v.append(float(ab[(ab["experiment"] == exp) & (ab["model"] == mdl) & (ab["variant"] == v0)]["ic_mean"].iloc[0]))
        var_v.append(float(ab[(ab["experiment"] == exp) & (ab["model"] == mdl) & (ab["variant"] == v1)]["ic_mean"].iloc[0]))

    xa = np.arange(len(labels_ab))
    wa = 0.34
    ax2.bar(xa - wa / 2, base_v, width=wa, color=PALETTE["gray"], label="基线 (21股票特征 / 等权)")
    colors_v = [PALETTE["teal"] if var_v[i] >= base_v[i] else PALETTE["red"] for i in range(len(var_v))]
    bars_v = ax2.bar(xa + wa / 2, var_v, width=wa, color=colors_v, label="改进变体 (绿升 / 红降)")
    for i, b in enumerate(bars_v):
        diff = var_v[i] - base_v[i]
        ax2.text(b.get_x() + b.get_width() / 2, var_v[i] + 0.0018, f"{var_v[i]:.3f}\n({diff:+.3f})", ha="center", va="bottom", fontsize=7.6, color="#1E293B")

    ax2.set_xticks(xa)
    ax2.set_xticklabels(labels_ab, fontsize=8.8)
    ax2.set_ylim(0, 0.092)
    ax2.set_ylabel("样本外月均 RankIC", fontsize=10)
    ax2.set_title("(b) Phase 4b 受控消融：宏观拼接与样本衰减", fontsize=11, fontweight="bold")
    h_base = patches.Patch(color=PALETTE["gray"], label="基线 (21股票特征 / 等权)")
    h_up = patches.Patch(color=PALETTE["teal"], label="变体提升")
    h_dn = patches.Patch(color=PALETTE["red"], label="变体下降")
    ax2.legend(handles=[h_base, h_up, h_dn], loc="upper left", ncol=2, fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    _clean_ax(ax2)

    fig.suptitle("图 4：多模型 Walk-Forward 样本外预测能力对比与消融实验", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "04_model_target_ablation_ic.png")


def plot_05_long_only_nav() -> None:
    nav_dir = get_processed_dir("full") / "backtest_navs"
    curves = [
        ("ew_tier1", "EW_Tier1 (净值 1.92)", PALETTE["amber"], "-", 2.0),
        ("elasticnet", "ElasticNet (净值 1.48)", PALETTE["navy"], "-", 2.1),
        ("ridge", "Ridge (净值 1.30)", PALETTE["teal"], "-", 1.5),
        ("mlp", "MLP (净值 1.27)", PALETTE["purple"], "-", 1.4),
        ("ml_ensemble", "ML_Ensemble (净值 1.24)", PALETTE["blue"], "-", 1.4),
        ("lgbm", "LightGBM (净值 1.06)", PALETTE["red"], "-", 1.4),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12.2, 9.8), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.3, 1.0]})

    # 基准与 gross 参考虚线
    ref = pd.read_parquet(nav_dir / "nav_ew_tier1_net_20bps.parquet")
    dates = pd.to_datetime(ref["date"])
    ax1.plot(dates, ref["bench_nav"], color="#64748B", linewidth=1.6, linestyle="-.", label="中证500基准 (1.01)")

    en_gross = pd.read_parquet(nav_dir / "nav_elasticnet_gross.parquet")
    ax1.plot(pd.to_datetime(en_gross["date"]), en_gross["nav"], color=PALETTE["navy"], linewidth=1.0, linestyle=":", alpha=0.6, label="ElasticNet 扣费前 (1.55)")

    for m, lbl, col, ls, lw in curves:
        df = pd.read_parquet(nav_dir / f"nav_{m}_net_20bps.parquet")
        d = pd.to_datetime(df["date"])
        ax1.plot(d, df["nav"], color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax2.plot(d, df["excess_nav"], color=col, linestyle=ls, linewidth=lw * 0.9, label=m)
        ex = df["excess_nav"].to_numpy(dtype=float)
        dd = ex / np.maximum.accumulate(ex) - 1.0
        if m in ("ew_tier1", "elasticnet", "lgbm"):
            ax3.plot(d, dd * 100, color=col, linewidth=1.4 if m != "lgbm" else 1.1, label=MODEL_LABELS[m])
            if m == "elasticnet":
                ax3.fill_between(d, dd * 100, 0, color=col, alpha=0.10)

    ax1.axhline(1.0, color="#94A3B8", linewidth=0.7)
    ax1.set_ylabel("组合净值 (初始=1.0)", fontsize=10)
    ax1.set_title("图 5：多头增强策略日频撮合净值、超额净值与动态回撤（top_k=50，双边千二扣费）", fontsize=12.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    _clean_ax(ax1)

    ax2.axhline(1.0, color="#334155", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("相对中证500\n超额净值", fontsize=10)
    _clean_ax(ax2)

    ax3.axhline(0, color="#334155", linewidth=0.8)
    ax3.set_ylabel("超额动态回撤 (%)", fontsize=10)
    ax3.legend(loc="lower left", ncol=3, fontsize=8.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _clean_ax(ax3)

    fig.text(0.01, -0.01, "注：t 月末收盘生成信号，t+1 月首日开盘成交；剔除 ST/停牌/上市不足120日，开盘涨停拦截买入、开盘跌停顺延卖出；双边千二=买0.05%+卖0.15%。", fontsize=8, color="#64748B")
    plt.tight_layout()
    _save(fig, "05_long_only_nav_and_excess.png")


def plot_06_quantile_10g() -> None:
    q_dir = REPORTS_DIR / "quantiles_rank"
    m_rank = pd.read_csv(REPORTS_DIR / "model_comparison_rank.csv").set_index("model")
    panels = ["ew_tier1", "elasticnet", "ridge", "lgbm"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharey=True)

    for ax, mdl in zip(axes.ravel(), panels):
        qdf = pd.read_csv(q_dir / f"quantile_10g_{mdl}.csv")
        g_cols = [f"G{i}" for i in range(1, 11)]
        ann_vals = [float(qdf[gc].mean()) * 12.0 * 100.0 for gc in g_cols]
        colors = [PALETTE["navy"] if v >= 0 else PALETTE["red"] for v in ann_vals]
        colors[-1] = PALETTE["teal"]  # Highlight G10
        ax.bar(g_cols, ann_vals, color=colors, alpha=0.88, width=0.68)
        ax.axhline(0, color="#334155", linewidth=0.9)

        mono = float(m_rank.loc[mdl, "monotonicity"])
        ls_ann = float(m_rank.loc[mdl, "ls_ann_ret"]) * 100.0
        ic = float(m_rank.loc[mdl, "ic_mean"])
        ax.set_title(f"{MODEL_LABELS[mdl]}  |  IC={ic:+.3f}, 单调性={mono:+.2f}, G10-G1={ls_ann:+.1f}%/年", fontsize=10.3, fontweight="bold")
        for idx, v in enumerate(ann_vals):
            va = "bottom" if v >= 0 else "top"
            off = 0.4 if v >= 0 else -0.4
            ax.text(idx, v + off, f"{v:+.1f}", ha="center", va=va, fontsize=7.5, color="#1E293B")
        _clean_ax(ax)

    axes[0, 0].set_ylim(-3.2, 11.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("相对中证500年化平均超额收益 (%)", fontsize=9.5)
    fig.suptitle("图 6：2021-2026 样本外 10 组分层年化超额收益与单调性检验", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "06_quantile_10g_monotonicity.png")


def plot_07_yearly_excess_and_decay() -> None:
    yb = pd.read_csv(REPORTS_DIR / "backtest_yearly_breakdown.csv")
    fg = pd.read_csv(REPORTS_DIR / "factor_group_yearly_ic.csv")

    model_order = ["ew_tier1", "elasticnet", "ols", "ridge", "mlp", "ml_ensemble", "lgbm"]
    piv = yb.pivot(index="model", columns="year", values="excess_ret").loc[model_order] * 100.0
    mat = piv.to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.2, 1.0]})

    im = ax1.imshow(mat, cmap="RdYlGn", vmin=-25.0, vmax=25.0, aspect="auto")
    ax1.set_xticks(np.arange(len(piv.columns)))
    ax1.set_xticklabels([str(c) for c in piv.columns], fontsize=9.5)
    ax1.set_yticks(np.arange(len(model_order)))
    ax1.set_yticklabels([MODEL_LABELS[m] for m in model_order], fontsize=9.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if abs(v) > 16 else "#0F172A"
            ax1.text(j, i, f"{v:+.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label("年度相对超额收益 (%)", fontsize=9)
    ax1.set_title("(a) 2021-2026 分年度 net_20bps 超额收益 (top_k=50)", fontsize=11, fontweight="bold")

    # 右：四大类因子年度平均 |RankIC| 演化
    group_colors = {
        "liquidity": PALETTE["navy"],
        "risk_volatility": PALETTE["teal"],
        "valuation_fundamental": PALETTE["amber"],
        "momentum_reversal": PALETTE["red"],
    }
    for gname in ("liquidity", "risk_volatility", "valuation_fundamental", "momentum_reversal"):
        sub = fg[fg["group"] == gname].sort_values("year")
        ax2.plot(sub["year"].astype(str), sub["mean_abs_ic"], marker="o", linewidth=2.1, markersize=5.5, color=group_colors[gname], label=GROUP_LABELS[gname])
    ax2.axvspan(3.65, 4.35, color="#FEE2E2", alpha=0.55, label="2025 拥挤衰减区")
    ax2.set_ylabel("大类平均 |RankIC| (原始口径)", fontsize=10)
    ax2.set_xlabel("收益兑现年份 (label_month)", fontsize=10)
    ax2.set_title("(b) 四大类因子 2021-2026 有效性演化归因", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    _clean_ax(ax2)

    fig.suptitle("图 7：2021-2026 样本外分年度超额收益拆解与 2025 拥挤衰减归因", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "07_yearly_excess_and_decay_2126.png")


def plot_08_shap_dashboard() -> None:
    sg = pd.read_csv(REPORTS_DIR / "shap_global_importance.csv")
    sm = pd.read_csv(REPORTS_DIR / "shap_stability_matrix.csv", index_col=0)
    dep = pd.read_csv(REPORTS_DIR / "shap_dependence_bins.csv")
    p5 = json.loads((REPORTS_DIR / "phase5_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(13.8, 9.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 0.95], hspace=0.38, wspace=0.34)

    # 左上：SHAP 全局 Top 12
    ax1 = fig.add_subplot(gs[0, :2])
    top12 = sg.head(12).iloc[::-1]
    colors_s = [PALETTE["teal"] if d >= 0 else PALETTE["red"] for d in top12["dir_spearman"]]
    ax1.barh(top12["factor"], top12["share_pct"], color=colors_s, alpha=0.88)
    for i, (_, r) in enumerate(top12.iterrows()):
        ax1.text(float(r["share_pct"]) + 0.3, i, f"{r['share_pct']:.1f}%  (dir={r['dir_spearman']:+.2f})", va="center", fontsize=7.8, color="#1E293B")
    ax1.set_xlim(0, max(top12["share_pct"]) + 8.5)
    ax1.set_xlabel("SHAP 绝对贡献占比 (%)", fontsize=9.5)
    gshare = p5["shap_group_share_pct"]
    ax1.set_title(
        f"(a) 全局 Top 12 贡献（流动性 {gshare['liquidity']:.1f}% | 估值基本面 {gshare['valuation_fundamental']:.1f}% | 动量 {gshare['momentum_reversal']:.1f}% | 波动率 {gshare['risk_volatility']:.1f}%）",
        fontsize=9.8, fontweight="bold",
    )
    _clean_ax(ax1, grid_axis="x")
    # 小图例说明方向颜色
    p_pos = patches.Patch(color=PALETTE["teal"], alpha=0.88, label="正向关系 (dir>0)")
    p_neg = patches.Patch(color=PALETTE["red"], alpha=0.88, label="负向关系 (dir<0)")
    ax1.legend(handles=[p_pos, p_neg], loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # 右上：6x6 年度排名稳定性热力图
    ax2 = fig.add_subplot(gs[0, 2:])
    mat = sm.to_numpy(dtype=float)
    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    yrs = [str(c) for c in sm.columns]
    ax2.set_xticks(np.arange(len(yrs)))
    ax2.set_yticks(np.arange(len(yrs)))
    ax2.set_xticklabels(yrs, fontsize=9.5)
    ax2.set_yticklabels(yrs, fontsize=9.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if v > 0.62 else "#0F172A"
            ax2.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("排名 Spearman 相关", fontsize=8.8)
    ax2.set_title(f"(b) 2021-2026 年度重要性排名稳定性（相邻年均值={p5['shap_adj_year_rank_corr_mean']:.3f}）", fontsize=10.2, fontweight="bold")

    # 底部 1x4：Top 4 核心因子 10 分位边际 SHAP 依赖曲线
    top4 = p5["shap_top4_dep_factors"]
    for idx, f in enumerate(top4):
        axd = fig.add_subplot(gs[1, idx])
        sub = dep[dep["factor"] == f].sort_values("val_mean")
        x_v = sub["val_mean"].to_numpy(dtype=float)
        y_m = sub["shap_mean"].to_numpy(dtype=float)
        y_s = sub["shap_std"].to_numpy(dtype=float) * 0.5  # 半倍标准差阴影带保持可读性
        axd.plot(x_v, y_m, color=PALETTE["navy"], marker="o", linewidth=2.0, markersize=4.5)
        axd.fill_between(x_v, y_m - y_s, y_m + y_s, color=PALETTE["navy"], alpha=0.14)
        axd.axhline(0, color="#64748B", linewidth=0.8, linestyle="--")
        axd.set_title(f"(c{idx+1}) {f} 边际依赖", fontsize=9.8, fontweight="bold")
        axd.set_xlabel("横截面秩特征均值 [-1, 1]", fontsize=8.5)
        if idx == 0:
            axd.set_ylabel("SHAP 值 (均值 ± 0.5σ)", fontsize=9)
        _clean_ax(axd)

    fig.suptitle("图 8：LightGBM 精确样本外 TreeSHAP 可解释性仪表盘（35,894 条 OOS 样本）", fontsize=13, fontweight="bold", y=0.99)
    _save(fig, "08_shap_importance_stability_dep.png")


def main() -> None:
    plot_01_single_factor_ic()
    plot_02_factor_decay_dumbbell()
    plot_03_factor_corr_heatmap()
    plot_04_model_target_ablation()
    plot_05_long_only_nav()
    plot_06_quantile_10g()
    plot_07_yearly_excess_and_decay()
    plot_08_shap_dashboard()
    print("All 8 figures generated successfully.")


if __name__ == "__main__":
    main()
