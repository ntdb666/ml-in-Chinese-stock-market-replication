"""严格时间顺序 Expanding / Rolling Walk-Forward 交叉验证与 5 大模型族训练模块。"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import calc_oos_r2, evaluate_single_factor
from src.utils import get_logger, ym_add, ym_diff

logger = get_logger("cv_models")

MACRO_INTERACTION_STOCK_COLS = [
    "idiovol",
    "std_turn",
    "volatility",
    "turn",
    "ep",
    "mve",
    "mom1m",
]


@dataclass
class WalkForwardFold:
    fold_id: int
    train_months: List[str]
    val_months: List[str]
    test_months: List[str]


class ExpandingWalkForwardCV:
    """Expanding / Rolling Walk-Forward 时间切分器（严禁随机 K-Fold，内置 label_month 防重叠断言）。"""

    def __init__(
        self,
        min_train_months: int = 23,
        val_months: int = 11,
        step_months: int = 12,
        gap_months: int = 1,
        window_type: str = "expanding",
        rolling_train_months: Optional[int] = None,
    ):
        if window_type not in ("expanding", "rolling"):
            raise ValueError(f"window_type 必须是 'expanding' 或 'rolling'，收到 {window_type}")
        self.min_train_months = min_train_months
        self.val_months = val_months
        self.step_months = step_months
        self.gap_months = gap_months
        self.window_type = window_type
        self.rolling_train_months = rolling_train_months or min_train_months

    def split(self, signal_months: Sequence[str]) -> List[WalkForwardFold]:
        months = sorted(set(signal_months))
        n = len(months)
        folds: List[WalkForwardFold] = []

        train_end = self.min_train_months
        fold_id = 0
        while True:
            val_start = train_end + self.gap_months
            val_end = val_start + self.val_months
            test_start = val_end
            test_end = min(test_start + self.step_months, n)

            if test_start >= n:
                break

            if self.window_type == "rolling":
                train_start = max(0, train_end - self.rolling_train_months)
                train_m = months[train_start:train_end]
            else:
                train_m = months[:train_end]

            val_m = months[val_start:val_end]
            test_m = months[test_start:test_end]
            if not train_m or not val_m or not test_m:
                break

            assert ym_add(max(train_m), 1) < min(val_m), (
                f"Fold {fold_id} train/val 标签重叠: "
                f"max(train.label)={ym_add(max(train_m), 1)}, min(val.signal)={min(val_m)}"
            )
            assert ym_add(max(val_m), 1) <= min(test_m), (
                f"Fold {fold_id} val/test 标签重叠: "
                f"max(val.label)={ym_add(max(val_m), 1)}, min(test.signal)={min(test_m)}"
            )

            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_months=train_m,
                    val_months=val_m,
                    test_months=test_m,
                )
            )
            fold_id += 1
            if test_end >= n:
                break
            train_end += self.step_months

        return folds


def add_cs_rank_target(
    df: pd.DataFrame,
    ret_col: str = "excess_ret_next_cc",
    out_col: str = "y_cs_rank",
    group_col: str = "signal_month",
) -> pd.DataFrame:
    """严格按单月截面将收益率按秩映射到 [-1, 1]（不跨月，绝不泄漏未来）。"""
    out = df.copy()
    out[out_col] = np.nan
    for _, idx in out.groupby(group_col, sort=False).groups.items():
        s = pd.to_numeric(out.loc[idx, ret_col], errors="coerce")
        n_valid = int(s.notna().sum())
        if n_valid >= 2:
            r = s.rank(method="average", na_option="keep")
            out.loc[idx, out_col] = (2.0 * (r - 1.0) / (n_valid - 1.0) - 1.0).to_numpy(dtype=float)
    return out


def build_macro_conditioned_features(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    stock_cols: Sequence[str],
    macro_cols: Sequence[str],
    add_interactions: bool = False,
    interaction_stock_cols: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """在每个 fold 内严格仅用训练集（按月去重）均值/方差标准化宏观变量，可选构造乘积交互项。"""
    s_cols = [c for c in stock_cols if c in tr_df.columns]
    m_cols = [c for c in macro_cols if c in tr_df.columns]

    if "signal_month" in tr_df.columns:
        tr_m_uniq = tr_df[["signal_month"] + m_cols].drop_duplicates(subset=["signal_month"])
    else:
        tr_m_uniq = tr_df[m_cols]

    means = {}
    stds = {}
    for mc in m_cols:
        vals = pd.to_numeric(tr_m_uniq[mc], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        mu = float(np.mean(vals)) if len(vals) > 0 else 0.0
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0
        means[mc] = mu
        stds[mc] = sd if sd > 1e-12 else 1.0

    def _transform(df_part: pd.DataFrame) -> np.ndarray:
        Xs = df_part[s_cols].fillna(0.0).to_numpy(dtype=np.float64)
        if not m_cols:
            return Xs
        Xm_list = []
        for mc in m_cols:
            raw = pd.to_numeric(df_part[mc], errors="coerce").fillna(means[mc]).to_numpy(dtype=np.float64)
            z = np.clip((raw - means[mc]) / stds[mc], -3.0, 3.0)
            Xm_list.append(z.reshape(-1, 1))
        Xm = np.hstack(Xm_list)

        parts = [Xs, Xm]
        if add_interactions:
            inter_cols = [
                c
                for c in (interaction_stock_cols or MACRO_INTERACTION_STOCK_COLS)
                if c in s_cols
            ]
            inter_idx = [s_cols.index(c) for c in inter_cols]
            inter_list = []
            for j in range(Xm.shape[1]):
                for k in inter_idx:
                    inter_list.append((Xs[:, k] * Xm[:, j]).reshape(-1, 1))
            if inter_list:
                parts.append(np.hstack(inter_list))
        return np.hstack(parts)

    feat_names = list(s_cols) + [f"{mc}_z" for mc in m_cols]
    if add_interactions and m_cols:
        inter_cols = [
            c
            for c in (interaction_stock_cols or MACRO_INTERACTION_STOCK_COLS)
            if c in s_cols
        ]
        for mc in m_cols:
            for sc in inter_cols:
                feat_names.append(f"{sc}_x_{mc}")

    return _transform(tr_df), _transform(va_df), _transform(te_df), feat_names


def _compute_exp_decay_weights(months: np.ndarray, ref_month: str, half_life: Optional[float]) -> Optional[np.ndarray]:
    if half_life is None or half_life <= 0:
        return None
    ages = np.array([max(0, ym_diff(ref_month, str(m))) for m in months], dtype=np.float64)
    w = np.power(0.5, ages / float(half_life))
    mean_w = float(np.mean(w))
    return w / mean_w if mean_w > 1e-12 else None


def _score_val_predictions(
    y_va: np.ndarray,
    pred_va: np.ndarray,
    val_months: Optional[np.ndarray],
    val_metric: str = "mse",
) -> float:
    """统一返回越大越好的验证得分：mse 返回 -MSE，rank_ic 返回月均 Spearman RankIC。"""
    if np.std(pred_va) < 1e-10 or not np.all(np.isfinite(pred_va)):
        return -1e18
    if val_metric == "mse":
        return -float(np.mean((y_va - pred_va) ** 2))
    if val_metric == "rank_ic":
        if val_months is None:
            corr, _ = stats.spearmanr(pred_va, y_va)
            return float(corr) if np.isfinite(corr) else -1e18
        ics = []
        for m in np.unique(val_months):
            mask = val_months == m
            yp_m = pred_va[mask]
            yt_m = y_va[mask]
            if len(yp_m) < 5 or np.std(yp_m) < 1e-10 or np.std(yt_m) < 1e-10:
                continue
            c, _ = stats.spearmanr(yp_m, yt_m)
            if np.isfinite(c):
                ics.append(float(c))
        return float(np.mean(ics)) if ics else -1e18
    raise ValueError(f"未知 val_metric: {val_metric}")


def _fit_predict_ols(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray,
    w_tr: Optional[np.ndarray] = None, w_tv: Optional[np.ndarray] = None,
    val_months: Optional[np.ndarray] = None, val_metric: str = "mse", target_scale: str = "raw",
) -> Tuple[np.ndarray, Dict]:
    model = LinearRegression()
    model.fit(np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]), sample_weight=w_tv)
    return model.predict(X_te), {"model": "ols"}


def _fit_predict_ridge(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray,
    w_tr: Optional[np.ndarray] = None, w_tv: Optional[np.ndarray] = None,
    val_months: Optional[np.ndarray] = None, val_metric: str = "mse", target_scale: str = "raw",
) -> Tuple[np.ndarray, Dict]:
    alphas = [1.0, 10.0, 100.0, 500.0, 2000.0, 10000.0]
    best_alpha = alphas[0]
    best_score = -np.inf
    for a in alphas:
        m = Ridge(alpha=a)
        m.fit(X_tr, y_tr, sample_weight=w_tr)
        score = _score_val_predictions(y_va, m.predict(X_va), val_months, val_metric)
        if score > best_score:
            best_score = score
            best_alpha = a
    best_model = Ridge(alpha=best_alpha)
    best_model.fit(np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]), sample_weight=w_tv)
    return best_model.predict(X_te), {"best_alpha": best_alpha, "val_score": float(best_score)}


def _fit_predict_elasticnet(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray,
    w_tr: Optional[np.ndarray] = None, w_tv: Optional[np.ndarray] = None,
    val_months: Optional[np.ndarray] = None, val_metric: str = "mse", target_scale: str = "raw",
) -> Tuple[np.ndarray, Dict]:
    # 按目标量级自适应 alpha 网格，并跳过全零退化组合
    if target_scale == "rank":
        alphas = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    else:
        alphas = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]

    best_params = None
    best_score = -np.inf
    for a in alphas:
        for l1 in [0.1, 0.5, 0.9]:
            m = ElasticNet(alpha=a, l1_ratio=l1, max_iter=8000, random_state=42)
            m.fit(X_tr, y_tr, sample_weight=w_tr)
            if int(np.sum(np.abs(m.coef_) > 1e-8)) == 0:
                continue
            score = _score_val_predictions(y_va, m.predict(X_va), val_months, val_metric)
            if score > best_score:
                best_score = score
                best_params = (a, l1)

    if best_params is None:
        # 极端兜底：最小正则
        best_params = (alphas[0] * 0.1, 0.1)

    a, l1 = best_params
    best_model = ElasticNet(alpha=a, l1_ratio=l1, max_iter=8000, random_state=42)
    best_model.fit(np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]), sample_weight=w_tv)
    n_nonzero = int(np.sum(np.abs(best_model.coef_) > 1e-8))
    return best_model.predict(X_te), {
        "best_alpha": a,
        "best_l1_ratio": l1,
        "n_nonzero_coef": n_nonzero,
        "val_score": float(best_score),
    }


def _fit_predict_lgbm(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray,
    w_tr: Optional[np.ndarray] = None, w_tv: Optional[np.ndarray] = None,
    val_months: Optional[np.ndarray] = None, val_metric: str = "mse", target_scale: str = "raw",
) -> Tuple[np.ndarray, Dict]:
    n_tr = len(X_tr)
    min_child = max(5, min(60, n_tr // 20))
    X_tr_arr = np.asarray(X_tr, dtype=np.float64)
    X_va_arr = np.asarray(X_va, dtype=np.float64)
    X_te_arr = np.asarray(X_te, dtype=np.float64)

    grid = [
        {"max_depth": 2, "num_leaves": 4, "learning_rate": 0.02},
        {"max_depth": 2, "num_leaves": 4, "learning_rate": 0.05},
        {"max_depth": 3, "num_leaves": 7, "learning_rate": 0.02},
        {"max_depth": 3, "num_leaves": 7, "learning_rate": 0.05},
        {"max_depth": 4, "num_leaves": 12, "learning_rate": 0.02},
        {"max_depth": 4, "num_leaves": 12, "learning_rate": 0.05},
    ]
    best_score = -np.inf
    best_booster = None
    best_cfg = None
    dtrain = lgb.Dataset(X_tr_arr, label=y_tr, weight=w_tr)
    dval = lgb.Dataset(X_va_arr, label=y_va, reference=dtrain)

    for cfg in grid:
        params = {
            "objective": "regression",
            "metric": "l2",
            "max_depth": cfg["max_depth"],
            "num_leaves": cfg["num_leaves"],
            "learning_rate": cfg["learning_rate"],
            "min_child_samples": min_child,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.7,
            "lambda_l1": 1.0,
            "lambda_l2": 10.0,
            "seed": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        best_it = int(booster.best_iteration or 1)
        pred_va = booster.predict(X_va_arr, num_iteration=best_it)
        score = _score_val_predictions(y_va, pred_va, val_months, val_metric)
        if score > best_score:
            best_score = score
            best_booster = booster
            best_cfg = {
                **cfg,
                "best_iteration": best_it,
                "val_score": float(score),
            }

    best_iter = best_cfg["best_iteration"]
    preds = best_booster.predict(X_te_arr, num_iteration=best_iter)
    contrib = best_booster.predict(X_te_arr, num_iteration=best_iter, pred_contrib=True)
    shap_vals = np.asarray(contrib[:, :-1], dtype=np.float32)
    gain_imp = best_booster.feature_importance(importance_type="gain")
    best_cfg["_shap_values"] = shap_vals
    best_cfg["_gain_importance"] = gain_imp.tolist()
    return preds, best_cfg


class _TabularMLP(nn.Module):
    """论文 NN2 风格轻量表格神经网络。"""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_single_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    w_tr: Optional[np.ndarray] = None,
    val_months: Optional[np.ndarray] = None,
    val_metric: str = "mse",
    target_scale: str = "raw",
    batch_size: int = 512,
    max_epochs: int = 60,
    patience: int = 8,
) -> Tuple[np.ndarray, float, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # 原始收益目标仅对训练标签缩尾 [1%, 99%]；秩目标本身已在 [-1, 1] 无需缩尾
    if target_scale == "raw":
        lo, hi = np.quantile(y_tr, [0.01, 0.99])
        y_tr_fit = np.clip(y_tr, lo, hi).astype(np.float32)
    else:
        y_tr_fit = y_tr.astype(np.float32)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr_fit, dtype=torch.float32)
    w_arr = np.ones(len(y_tr), dtype=np.float32) if w_tr is None else w_tr.astype(np.float32)
    w_tr_t = torch.tensor(w_arr, dtype=torch.float32)

    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t, w_tr_t), batch_size=batch_size, shuffle=True)
    model = _TabularMLP(X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_score = -float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb, wb in loader:
            if len(xb) < 2:
                continue
            xb = xb.to(device)
            yb = yb.to(device)
            wb = wb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = torch.mean(wb * (pred - yb) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(X_va_t).cpu().numpy().astype(np.float64)
        va_score = _score_val_predictions(y_va, va_pred, val_months, val_metric)

        if va_score > best_val_score + 1e-8:
            best_val_score = va_score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred = model(X_te_t).cpu().numpy().astype(np.float64)
    return te_pred, best_val_score, best_epoch


def _fit_predict_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray,
    w_tr: Optional[np.ndarray] = None, w_tv: Optional[np.ndarray] = None,
    val_months: Optional[np.ndarray] = None, val_metric: str = "mse", target_scale: str = "raw",
) -> Tuple[np.ndarray, Dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidates = [(1e-3, 1e-2), (5e-4, 5e-2)]
    best_cfg = candidates[0]
    best_score = -float("inf")
    best_epoch_sel = 0

    for lr, wd in candidates:
        _, vs, ep = _train_single_mlp(
            X_tr, y_tr, X_va, y_va, X_te, lr=lr, weight_decay=wd, seed=42, device=device,
            w_tr=w_tr, val_months=val_months, val_metric=val_metric, target_scale=target_scale,
        )
        if vs > best_score:
            best_score = vs
            best_cfg = (lr, wd)
            best_epoch_sel = ep

    lr_best, wd_best = best_cfg
    preds_list = []
    val_scores = []
    for seed in (42, 102, 202):
        p, vs, _ = _train_single_mlp(
            X_tr, y_tr, X_va, y_va, X_te, lr=lr_best, weight_decay=wd_best, seed=seed, device=device,
            w_tr=w_tr, val_months=val_months, val_metric=val_metric, target_scale=target_scale,
        )
        preds_list.append(p)
        val_scores.append(vs)
    pred_ens = np.mean(np.stack(preds_list, axis=0), axis=0)
    return pred_ens, {
        "lr": lr_best,
        "weight_decay": wd_best,
        "device": str(device),
        "best_epoch_seed42": int(best_epoch_sel),
        "ens_mean_val_score": float(np.mean(val_scores)),
    }


MODEL_REGISTRY = {
    "ols": _fit_predict_ols,
    "ridge": _fit_predict_ridge,
    "elasticnet": _fit_predict_elasticnet,
    "lgbm": _fit_predict_lgbm,
    "mlp": _fit_predict_mlp,
}


def run_walk_forward_models(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "excess_ret_next_cc",
    eval_ret_col: Optional[str] = None,
    models: Sequence[str] = ("ols", "ridge", "elasticnet", "lgbm", "mlp"),
    cv_cfg: Optional[Dict] = None,
    macro_cols: Optional[Sequence[str]] = None,
    add_macro_interactions: bool = False,
    return_shap: bool = False,
    val_metric: str = "mse",
    target_scale: str = "raw",
    half_life_months: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict]] | Tuple[pd.DataFrame, pd.DataFrame, List[Dict], pd.DataFrame]:
    """执行 Expanding / Rolling Walk-Forward 训练与样本外预测。"""
    cfg = cv_cfg or {
        "min_train_months": 23,
        "val_months": 11,
        "step_months": 12,
        "gap_months": 1,
    }
    eval_col = eval_ret_col or target_col
    work = df.dropna(subset=[target_col, eval_col]).copy()
    stock_cols = [c for c in feature_cols if c in work.columns]
    m_cols = [c for c in (macro_cols or []) if c in work.columns]

    cv = ExpandingWalkForwardCV(**cfg)
    folds = cv.split(work["signal_month"].unique().tolist())
    if not folds:
        raise ValueError(
            f"样本月数不足以切分 Walk-Forward fold（总月数={work['signal_month'].nunique()}, cfg={cfg}）"
        )

    logger.info(
        f"Walk-Forward ({cfg.get('window_type', 'expanding')}, target={target_col}, "
        f"val_metric={val_metric}, half_life={half_life_months}) 切分完成: {len(folds)} 个 fold, "
        f"OOS signal={folds[0].test_months[0]} -> {folds[-1].test_months[-1]}"
    )

    oos_chunks: List[pd.DataFrame] = []
    shap_chunks: List[pd.DataFrame] = []
    fold_logs: List[Dict] = []

    meta_cols = ["signal_month", "label_month", "code"]
    for extra in ("ret_next_cc", "bench_ret_next_cc", "excess_ret_next_cc", target_col):
        if extra in work.columns and extra not in meta_cols:
            meta_cols.append(extra)

    for f in folds:
        tr_df = work[work["signal_month"].isin(f.train_months)]
        va_df = work[work["signal_month"].isin(f.val_months)]
        te_df = work[work["signal_month"].isin(f.test_months)]

        if m_cols:
            X_tr, X_va, X_te, used_feat_names = build_macro_conditioned_features(
                tr_df, va_df, te_df, stock_cols, m_cols, add_interactions=add_macro_interactions
            )
        else:
            X_tr = tr_df[stock_cols].fillna(0.0).to_numpy(dtype=np.float64)
            X_va = va_df[stock_cols].fillna(0.0).to_numpy(dtype=np.float64)
            X_te = te_df[stock_cols].fillna(0.0).to_numpy(dtype=np.float64)
            used_feat_names = list(stock_cols)

        y_tr = tr_df[target_col].to_numpy(dtype=np.float64)
        y_va = va_df[target_col].to_numpy(dtype=np.float64)
        va_months_arr = va_df["signal_month"].to_numpy()

        # 指数衰减样本权重（参考锚点为验证期末 / 训练集期末）
        w_tr = _compute_exp_decay_weights(tr_df["signal_month"].to_numpy(), max(f.train_months), half_life_months)
        tv_months = np.concatenate([tr_df["signal_month"].to_numpy(), va_months_arr])
        w_tv = _compute_exp_decay_weights(tv_months, max(f.val_months), half_life_months)

        chunk = te_df[meta_cols].copy()
        chunk["y_true"] = te_df[eval_col].to_numpy(dtype=np.float64)
        chunk["y_target"] = te_df[target_col].to_numpy(dtype=np.float64)
        chunk["fold_id"] = f.fold_id

        fold_meta: Dict = {
            "fold_id": f.fold_id,
            "train_range": f"{f.train_months[0]}~{f.train_months[-1]}",
            "val_range": f"{f.val_months[0]}~{f.val_months[-1]}",
            "test_range": f"{f.test_months[0]}~{f.test_months[-1]}",
            "n_train": int(len(tr_df)),
            "n_val": int(len(va_df)),
            "n_test": int(len(te_df)),
            "n_features": int(len(used_feat_names)),
            "models": {},
        }

        for mname in models:
            if mname not in MODEL_REGISTRY:
                raise ValueError(f"未注册模型: {mname}")
            preds, info = MODEL_REGISTRY[mname](
                X_tr, y_tr, X_va, y_va, X_te,
                w_tr=w_tr, w_tv=w_tv,
                val_months=va_months_arr,
                val_metric=val_metric,
                target_scale=target_scale,
            )
            chunk[f"pred_{mname}"] = preds

            shap_vals = info.pop("_shap_values", None)
            info.pop("_gain_importance", None)
            fold_meta["models"][mname] = info

            if return_shap and mname == "lgbm" and shap_vals is not None:
                s_df = pd.DataFrame(shap_vals, columns=used_feat_names)
                s_df.insert(0, "fold_id", f.fold_id)
                s_df.insert(0, "code", te_df["code"].to_numpy())
                s_df.insert(0, "label_month", te_df["label_month"].to_numpy())
                s_df.insert(0, "signal_month", te_df["signal_month"].to_numpy())
                shap_chunks.append(s_df)

        oos_chunks.append(chunk)
        fold_logs.append(fold_meta)
        logger.info(
            f"  Fold {f.fold_id} 完成: test={f.test_months[0]}~{f.test_months[-1]} ({len(te_df)} 行)"
        )

    pred_df = (
        pd.concat(oos_chunks, ignore_index=True)
        .sort_values(["signal_month", "code"])
        .reset_index(drop=True)
    )

    summary_rows = []
    for mname in models:
        pcol = f"pred_{mname}"
        r2_info = calc_oos_r2(pred_df["y_target"], pred_df[pcol])
        ev = evaluate_single_factor(pred_df, pcol, ret_col="y_true", n_groups=10)
        q_df = ev["quantile_df"]
        top10_ex = float(q_df["G10"].mean()) if (not q_df.empty and "G10" in q_df.columns) else np.nan
        summary_rows.append(
            {
                "model": mname,
                "n_obs": r2_info["n_obs"],
                "n_months": ev["n_months"],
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
        )
    summary_df = pd.DataFrame(summary_rows)

    if return_shap:
        shap_df = (
            pd.concat(shap_chunks, ignore_index=True)
            .sort_values(["signal_month", "code"])
            .reset_index(drop=True)
            if shap_chunks
            else pd.DataFrame()
        )
        return pred_df, summary_df, fold_logs, shap_df
    return pred_df, summary_df, fold_logs
