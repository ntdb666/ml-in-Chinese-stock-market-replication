"""开源数据拉取模块（Baostock + AKShare），支持 Parquet 缓存、断点续传与后复权校验。"""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import socket
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import akshare as ak
import baostock as bs
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from config import BENCHMARK_CODES, get_raw_dir
from src.utils import get_logger, load_parquet, save_parquet

logger = get_logger("data_fetch")

KLINE_FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,"
    "turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM,isST"
)
BENCH_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,pctChg"


class BaostockSession:
    """上下文管理器：管理 Baostock 登录与退出。"""

    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        self.logged_in = False

    def __enter__(self) -> "BaostockSession":
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            lg = bs.login()
            if lg.error_code == "0":
                self.logged_in = True
                return self
            last_err = f"{lg.error_code}: {lg.error_msg}"
            logger.warning(f"Baostock 登录失败 (第 {attempt} 次): {last_err}")
            time.sleep(1.5 * attempt)
        raise RuntimeError(f"Baostock 登录失败: {last_err}")

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.logged_in:
            try:
                bs.logout()
            except Exception as e:
                logger.warning(f"Baostock 登出异常: {e}")
            self.logged_in = False


def _rs_to_df(rs) -> pd.DataFrame:
    """将 Baostock ResultData 转为 DataFrame。"""
    rows: List[List[str]] = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(f"Baostock 查询错误 {rs.error_code}: {rs.error_msg}")
    return pd.DataFrame(rows, columns=rs.fields)


def select_mvp_stocks(cons_df: pd.DataFrame, n_stocks: int = 20) -> List[str]:
    """从成分股中按代码均匀抽取 MVP 样本，优先包含 2-3 只创业板 sz.300。"""
    codes = sorted(cons_df["code"].dropna().unique().tolist())
    if len(codes) <= n_stocks:
        return codes

    gem_codes = [c for c in codes if c.startswith(("sz.300", "sz.301"))]
    main_codes = [c for c in codes if not c.startswith(("sz.300", "sz.301"))]

    n_gem = min(3, len(gem_codes)) if len(gem_codes) >= 2 else len(gem_codes)
    n_main = n_stocks - n_gem

    def _even_pick(arr: List[str], k: int) -> List[str]:
        if k <= 0:
            return []
        idx = np.linspace(0, len(arr) - 1, k, dtype=int)
        # 确保索引不重复
        picked = []
        used = set()
        for i in idx:
            while i in used and i + 1 < len(arr):
                i += 1
            used.add(int(i))
            picked.append(arr[int(i)])
        return picked

    selected = sorted(set(_even_pick(main_codes, n_main) + _even_pick(gem_codes, n_gem)))
    # 如果仍有空缺，从剩余代码补齐
    if len(selected) < n_stocks:
        for c in codes:
            if c not in selected:
                selected.append(c)
            if len(selected) >= n_stocks:
                break
    return sorted(selected)


def fetch_zz500_constituents(
    dates: Sequence[str],
    save_path: Path,
    force: bool = False,
) -> pd.DataFrame:
    """按历史日期拉取中证 500 动态成分股，避免幸存者偏差。"""
    existing = pd.DataFrame()
    done_dates = set()
    if save_path.exists() and not force:
        existing = load_parquet(save_path)
        done_dates = set(existing["date"].astype(str).unique().tolist())

    todo_dates = [d for d in dates if d not in done_dates]
    if not todo_dates:
        logger.info(f"成分股缓存已完整命中: {save_path} ({len(existing)} 行)")
        return existing

    frames = [existing] if not existing.empty else []
    with BaostockSession():
        for d in tqdm(todo_dates, desc="拉取中证500成分股"):
            rs = bs.query_zz500_stocks(date=d)
            df = _rs_to_df(rs)
            if df.empty:
                logger.warning(f"日期 {d} 返回中证 500 成分股为空")
                continue
            df["date"] = d
            df["year_month"] = d[:7]
            df = df[["date", "year_month", "code", "code_name"]]
            frames.append(df)

    result = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["date", "code"]
    )
    save_parquet(result, save_path)
    logger.info(f"中证 500 成分股已保存: {save_path} ({len(result)} 行)")
    return result


def _extract_industry_l1(ind_str: str) -> str:
    """提取证监会行业大类字母，如 'J66货币金融服务' -> 'J'。"""
    if not isinstance(ind_str, str) or not ind_str.strip():
        return "UNKNOWN"
    m = re.match(r"^\s*([A-Z])", ind_str.strip())
    return m.group(1) if m else "UNKNOWN"


def fetch_stock_basic_and_industry(
    codes: Sequence[str],
    basic_path: Path,
    industry_path: Path,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """拉取股票基础信息（上市/退市日）与证监会行业分类。"""
    codes_set = set(codes)
    need_basic = force or not basic_path.exists()
    need_ind = force or not industry_path.exists()

    basic_df = load_parquet(basic_path) if not need_basic else pd.DataFrame()
    ind_df = load_parquet(industry_path) if not need_ind else pd.DataFrame()

    if not need_basic:
        missing_b = codes_set - set(basic_df["code"].unique())
        if missing_b:
            need_basic = True
    if not need_ind:
        missing_i = codes_set - set(ind_df["code"].unique())
        if missing_i:
            need_ind = True

    if not need_basic and not need_ind:
        logger.info("股票基础信息与行业分类缓存命中")
        return basic_df, ind_df

    with BaostockSession():
        if need_basic:
            try:
                all_basic = _rs_to_df(bs.query_stock_basic())
                if not all_basic.empty:
                    basic_df = all_basic[all_basic["code"].isin(codes_set)].copy()
            except Exception as e:
                logger.warning(f"全量 query_stock_basic 失败，改为逐股查询: {e}")
                basic_df = pd.DataFrame()

            missing_b = sorted(codes_set - set(basic_df.get("code", pd.Series(dtype=str)).unique()))
            if missing_b:
                rows = [basic_df] if not basic_df.empty else []
                for c in tqdm(missing_b, desc="逐股拉取basic"):
                    sub = _rs_to_df(bs.query_stock_basic(code=c))
                    if not sub.empty:
                        rows.append(sub)
                basic_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

            if not basic_df.empty:
                basic_df["ipoDate"] = pd.to_datetime(basic_df["ipoDate"], errors="coerce")
                basic_df["outDate"] = pd.to_datetime(basic_df["outDate"], errors="coerce")
                basic_df = basic_df.drop_duplicates(subset=["code"]).reset_index(drop=True)
                save_parquet(basic_df, basic_path)
                logger.info(f"股票基础信息已保存: {basic_path} ({len(basic_df)} 只)")

        if need_ind:
            try:
                all_ind = _rs_to_df(bs.query_stock_industry())
                if not all_ind.empty:
                    ind_df = all_ind[all_ind["code"].isin(codes_set)].copy()
            except Exception as e:
                logger.warning(f"全量 query_stock_industry 失败，改为逐股查询: {e}")
                ind_df = pd.DataFrame()

            missing_i = sorted(codes_set - set(ind_df.get("code", pd.Series(dtype=str)).unique()))
            if missing_i:
                rows = [ind_df] if not ind_df.empty else []
                for c in tqdm(missing_i, desc="逐股拉取行业"):
                    sub = _rs_to_df(bs.query_stock_industry(code=c))
                    if not sub.empty:
                        rows.append(sub)
                ind_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

            if not ind_df.empty:
                ind_df = ind_df.drop_duplicates(subset=["code"]).reset_index(drop=True)
                ind_df["industry_l1"] = ind_df["industry"].apply(_extract_industry_l1)
                save_parquet(ind_df, industry_path)
                logger.info(f"行业分类已保存: {industry_path} ({len(ind_df)} 只)")

    return basic_df, ind_df


def _clean_kline_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    num_cols = [
        "open", "high", "low", "close", "preclose", "volume", "amount",
        "turn", "tradestatus", "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "isST",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _clean_adj_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["dividOperateDate"] = pd.to_datetime(df["dividOperateDate"], errors="coerce")
    for c in ["foreAdjustFactor", "backAdjustFactor", "adjustFactor"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_daily_kline_and_adj(
    codes: Sequence[str],
    start_date: str,
    end_date: str,
    kline_path: Path,
    adj_path: Path,
    force: bool = False,
    save_every: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """拉取不复权日线（adjustflag=3）和全历史复权因子（自 1990-01-01 起）。"""
    codes_list = sorted(set(codes))
    kline_existing = pd.DataFrame()
    adj_existing = pd.DataFrame()
    done_codes = set()
    done_adj_codes = set()

    if not force and kline_path.exists():
        kline_existing = load_parquet(kline_path)
        done_codes = set(kline_existing["code"].unique())
    if not force and adj_path.exists():
        adj_existing = load_parquet(adj_path)
        done_adj_codes = set(adj_existing["code"].unique())

    # 对复权因子而言，有些股票从未分红返回空表；若 kline 已完成且不强制重拉，视为已完成
    todo_codes = [c for c in codes_list if c not in done_codes]
    todo_adj_only = [
        c for c in codes_list if c in done_codes and c not in done_adj_codes and force
    ]

    if not todo_codes and not todo_adj_only:
        logger.info(
            f"日线与复权因子缓存命中: kline={len(kline_existing)} 行, adj={len(adj_existing)} 行"
        )
        return kline_existing, adj_existing

    k_frames = [kline_existing] if not kline_existing.empty else []
    a_frames = [adj_existing] if not adj_existing.empty else []

    with BaostockSession():
        for idx, c in enumerate(tqdm(todo_codes, desc="拉取日线与复权因子"), start=1):
            rs_k = bs.query_history_k_data_plus(
                c,
                KLINE_FIELDS,
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="3",
            )
            dk = _clean_kline_df(_rs_to_df(rs_k))
            if not dk.empty:
                k_frames.append(dk)

            rs_a = bs.query_adjust_factor(
                code=c, start_date="1990-01-01", end_date=end_date
            )
            da = _clean_adj_df(_rs_to_df(rs_a))
            if not da.empty:
                a_frames.append(da)

            if idx % save_every == 0:
                if k_frames:
                    k_tmp = pd.concat(k_frames, ignore_index=True).drop_duplicates(
                        subset=["code", "date"]
                    )
                    save_parquet(k_tmp, kline_path)
                    k_frames = [k_tmp]
                if a_frames:
                    a_tmp = pd.concat(a_frames, ignore_index=True).drop_duplicates(
                        subset=["code", "dividOperateDate"]
                    )
                    save_parquet(a_tmp, adj_path)
                    a_frames = [a_tmp]

    kline_df = (
        pd.concat(k_frames, ignore_index=True)
        .drop_duplicates(subset=["code", "date"])
        .sort_values(["code", "date"])
        .reset_index(drop=True)
        if k_frames
        else pd.DataFrame()
    )
    adj_df = (
        pd.concat(a_frames, ignore_index=True)
        .drop_duplicates(subset=["code", "dividOperateDate"])
        .sort_values(["code", "dividOperateDate"])
        .reset_index(drop=True)
        if a_frames
        else pd.DataFrame()
    )
    save_parquet(kline_df, kline_path)
    save_parquet(adj_df, adj_path)
    logger.info(f"日线保存: {len(kline_df)} 行; 复权因子保存: {len(adj_df)} 行")
    return kline_df, adj_df


def verify_back_adjust(
    codes_sample: Sequence[str],
    start_date: str,
    end_date: str,
    daily_df: pd.DataFrame,
    adj_df: pd.DataFrame,
) -> Dict[str, object]:
    """校验 unadj * backAdjustFactor 合成的后复权收益率与 Baostock adjustflag=1 是否一致。"""
    sample = list(codes_sample)
    # 优先挑选区间内有除权记录的股票
    if not adj_df.empty:
        in_win = adj_df[
            (adj_df["dividOperateDate"] >= pd.Timestamp(start_date))
            & (adj_df["dividOperateDate"] <= pd.Timestamp(end_date))
        ]
        div_codes = in_win["code"].value_counts().index.tolist()
        picked = [c for c in div_codes if c in set(sample)][:3]
        for c in sample:
            if c not in picked and len(picked) < 3:
                picked.append(c)
        sample = picked
    else:
        sample = sample[:3]

    details = []
    max_abs_diff = 0.0
    max_price_rel_diff = 0.0

    with BaostockSession():
        for code in sample:
            rs = bs.query_history_k_data_plus(
                code,
                "date,code,open,close,preclose,tradestatus",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="1",
            )
            bf = _rs_to_df(rs)
            if bf.empty:
                continue
            bf["date"] = pd.to_datetime(bf["date"])
            for col in ["open", "close", "preclose", "tradestatus"]:
                bf[col] = pd.to_numeric(bf[col], errors="coerce")
            bf = bf.sort_values("date").reset_index(drop=True)
            bf["ret_bs_af1"] = bf["close"] / bf["preclose"] - 1.0

            sub_d = daily_df[daily_df["code"] == code].sort_values("date").copy()
            sub_a = (
                adj_df[adj_df["code"] == code]
                .sort_values("dividOperateDate")
                .copy()
            )
            if not sub_a.empty:
                merged = pd.merge_asof(
                    sub_d,
                    sub_a[["dividOperateDate", "backAdjustFactor"]],
                    left_on="date",
                    right_on="dividOperateDate",
                    direction="backward",
                )
                merged["backAdjustFactor"] = merged["backAdjustFactor"].fillna(1.0)
            else:
                merged = sub_d.copy()
                merged["backAdjustFactor"] = 1.0

            merged["syn_adj_close"] = merged["close"] * merged["backAdjustFactor"]
            merged["ret_syn"] = merged["syn_adj_close"].pct_change(fill_method=None)

            cmp = merged[["date", "tradestatus", "syn_adj_close", "ret_syn"]].merge(
                bf[["date", "close", "ret_bs_af1"]].rename(
                    columns={"close": "bs_af1_close"}
                ),
                on="date",
                how="inner",
            )
            cmp = cmp[cmp["tradestatus"] == 1].copy()
            ret_diff = (cmp["ret_syn"] - cmp["ret_bs_af1"]).abs().dropna()
            price_rel = (
                (cmp["syn_adj_close"] - cmp["bs_af1_close"]).abs()
                / cmp["bs_af1_close"].replace(0, np.nan)
            ).dropna()

            d_max = float(ret_diff.max()) if not ret_diff.empty else 0.0
            p_max = float(price_rel.max()) if not price_rel.empty else 0.0
            max_abs_diff = max(max_abs_diff, d_max)
            max_price_rel_diff = max(max_price_rel_diff, p_max)
            details.append(
                {
                    "code": code,
                    "n_days": len(cmp),
                    "n_div_events": len(sub_a),
                    "max_ret_diff": d_max,
                    "mean_ret_diff": float(ret_diff.mean()) if not ret_diff.empty else 0.0,
                    "max_price_rel_diff": p_max,
                }
            )

    summary = {
        "codes_checked": sample,
        "max_ret_diff": max_abs_diff,
        "max_price_rel_diff": max_price_rel_diff,
        "passed": max_abs_diff < 1e-4,
        "details": details,
    }
    logger.info(
        f"后复权校验完成: checked={sample}, max_ret_diff={max_abs_diff:.3e}, "
        f"max_price_rel_diff={max_price_rel_diff:.3e}, passed={summary['passed']}"
    )
    return summary


def fetch_quarterly_financials(
    codes: Sequence[str],
    years: Sequence[int],
    save_path: Path,
    force: bool = False,
    save_every: int = 50,
) -> pd.DataFrame:
    """拉取季报盈利指标（ROE、总/流通股本）与成长指标（YOYNI/YOYPNI）。"""
    codes_list = sorted(set(codes))
    years_list = sorted(set(years))
    existing = pd.DataFrame()
    done_pairs = set()

    if not force and save_path.exists():
        existing = load_parquet(save_path)
        if not existing.empty:
            for row in (
                existing[["code", "query_year", "query_quarter"]]
                .drop_duplicates()
                .itertuples(index=False)
            ):
                done_pairs.add((row.code, int(row.query_year), int(row.query_quarter)))

    # 用独立标记文件记录已查询但为空的 (code, year, quarter)，避免反复请求无财报季度
    # 为简单起见，按 code 维度判断是否已全量拉完：若该 code 在现有缓存中已存在且非强制，仅补充新年份
    cached_code_years = set()
    if not existing.empty:
        for row in (
            existing[["code", "query_year"]].drop_duplicates().itertuples(index=False)
        ):
            cached_code_years.add((row.code, int(row.query_year)))

    todo_codes = [
        c for c in codes_list if any((c, y) not in cached_code_years for y in years_list)
    ]
    if not todo_codes:
        logger.info(f"季报数据缓存已命中: {save_path} ({len(existing)} 行)")
        return existing

    frames = [existing] if not existing.empty else []
    profit_cols = [
        "code", "pubDate", "statDate", "roeAvg", "netProfit",
        "epsTTM", "totalShare", "liqaShare",
    ]
    growth_cols = ["code", "pubDate", "statDate", "YOYNI", "YOYPNI"]

    with BaostockSession():
        for idx, code in enumerate(tqdm(todo_codes, desc="拉取季度财务数据"), start=1):
            code_rows = []
            for y in years_list:
                if (code, y) in cached_code_years and not force:
                    continue
                for q in (1, 2, 3, 4):
                    if (code, y, q) in done_pairs and not force:
                        continue
                    df_p = _rs_to_df(bs.query_profit_data(code=code, year=y, quarter=q))
                    df_g = _rs_to_df(bs.query_growth_data(code=code, year=y, quarter=q))
                    if df_p.empty and df_g.empty:
                        continue
                    dp = df_p[[c for c in profit_cols if c in df_p.columns]] if not df_p.empty else pd.DataFrame(columns=["code", "statDate"])
                    dg = df_g[[c for c in growth_cols if c in df_g.columns]] if not df_g.empty else pd.DataFrame(columns=["code", "statDate"])
                    if "pubDate" in dp.columns and "pubDate" in dg.columns:
                        dg = dg.rename(columns={"pubDate": "pubDate_growth"})
                    m = pd.merge(dp, dg, on=["code", "statDate"], how="outer")
                    if "pubDate_growth" in m.columns:
                        if "pubDate" in m.columns:
                            m["pubDate"] = m["pubDate"].replace("", np.nan).fillna(
                                m["pubDate_growth"].replace("", np.nan)
                            )
                        else:
                            m["pubDate"] = m["pubDate_growth"].replace("", np.nan)
                        m = m.drop(columns=["pubDate_growth"])
                    m["query_year"] = y
                    m["query_quarter"] = q
                    code_rows.append(m)
            if code_rows:
                sub = pd.concat(code_rows, ignore_index=True)
                frames.append(sub)
            if idx % save_every == 0 and frames:
                tmp = pd.concat(frames, ignore_index=True).drop_duplicates(
                    subset=["code", "statDate"]
                )
                save_parquet(tmp, save_path)
                frames = [tmp]

    if frames:
        fin_df = pd.concat(frames, ignore_index=True).drop_duplicates(
            subset=["code", "statDate"]
        )
        fin_df["pubDate"] = pd.to_datetime(fin_df["pubDate"], errors="coerce")
        fin_df["statDate"] = pd.to_datetime(fin_df["statDate"], errors="coerce")
        for col in ["roeAvg", "netProfit", "epsTTM", "totalShare", "liqaShare", "YOYNI", "YOYPNI"]:
            if col in fin_df.columns:
                fin_df[col] = pd.to_numeric(fin_df[col], errors="coerce")
        fin_df = fin_df.sort_values(["code", "statDate"]).reset_index(drop=True)
    else:
        fin_df = pd.DataFrame()

    save_parquet(fin_df, save_path)
    logger.info(f"季报数据已保存: {save_path} ({len(fin_df)} 行)")
    return fin_df


def fetch_benchmarks(
    start_date: str,
    end_date: str,
    save_path: Path,
    force: bool = False,
) -> pd.DataFrame:
    """拉取基准指数日线（上证综指、沪深300、中证500）。"""
    if save_path.exists() and not force:
        df = load_parquet(save_path)
        if set(BENCHMARK_CODES.values()).issubset(set(df["code"].unique())):
            logger.info(f"基准指数缓存命中: {save_path} ({len(df)} 行)")
            return df

    frames = []
    with BaostockSession():
        for name, code in BENCHMARK_CODES.items():
            rs = bs.query_history_k_data_plus(
                code,
                BENCH_FIELDS,
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="3",
            )
            df = _rs_to_df(rs)
            df["date"] = pd.to_datetime(df["date"])
            for col in ["open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["ret_d"] = df["close"] / df["preclose"] - 1.0
            df["name"] = name
            frames.append(df)

    bench_df = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    save_parquet(bench_df, save_path)
    logger.info(f"基准指数已保存: {save_path} ({len(bench_df)} 行)")
    return bench_df


def _parse_cn_ym(text: str) -> Optional[str]:
    m = re.search(r"(\d{4})\D+(\d{1,2})", str(text))
    if not m:
        return None
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}"


def fetch_macro_data(save_path: Path, force: bool = False) -> pd.DataFrame:
    """从 AKShare 拉取月度 CPI 同比与 M2 同比增速。"""
    if save_path.exists() and not force:
        df = load_parquet(save_path)
        logger.info(f"宏观数据缓存命中: {save_path} ({len(df)} 行)")
        return df

    cpi_raw = ak.macro_china_cpi()
    cpi = pd.DataFrame(
        {
            "year_month": cpi_raw["月份"].apply(_parse_cn_ym),
            "cpi_yoy": pd.to_numeric(cpi_raw["全国-同比增长"], errors="coerce"),
        }
    ).dropna(subset=["year_month"])

    m2_raw = ak.macro_china_money_supply()
    m2 = pd.DataFrame(
        {
            "year_month": m2_raw["月份"].apply(_parse_cn_ym),
            "m2_yoy": pd.to_numeric(
                m2_raw["货币和准货币(M2)-同比增长"], errors="coerce"
            ),
        }
    ).dropna(subset=["year_month"])

    macro_df = (
        pd.merge(cpi, m2, on="year_month", how="outer")
        .drop_duplicates(subset=["year_month"])
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    save_parquet(macro_df, save_path)
    logger.info(
        f"宏观数据已保存: {save_path} ({len(macro_df)} 行, "
        f"{macro_df['year_month'].min()} -> {macro_df['year_month'].max()})"
    )
    return macro_df


def _empty_kline_df() -> pd.DataFrame:
    cols = [
        "date", "code", "open", "high", "low", "close", "preclose",
        "volume", "amount", "turn", "tradestatus", "pctChg",
        "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "isST",
    ]
    df = pd.DataFrame(columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _empty_adj_df() -> pd.DataFrame:
    cols = ["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"]
    df = pd.DataFrame(columns=cols)
    df["dividOperateDate"] = pd.to_datetime(df["dividOperateDate"])
    return df


def _safe_bs_relogin(max_retries: int = 3) -> bool:
    try:
        bs.logout()
    except Exception:
        pass
    for attempt in range(1, max_retries + 1):
        time.sleep(1.5 * attempt)
        try:
            lg = bs.login()
            if lg.error_code == "0":
                return True
        except Exception:
            pass
    return False


def _fetch_kline_adj_worker(
    worker_id: int,
    codes: List[str],
    start_date: str,
    end_date: str,
    kline_shard_dir: str,
    adj_shard_dir: str,
    result_queue,
) -> None:
    """独立进程 worker：持有 Baostock 长连接，逐股拉取日线与复权因子并原子写入分片 Parquet。"""
    socket.setdefaulttimeout(30)
    time.sleep(worker_id * 0.5)
    k_dir = Path(kline_shard_dir)
    a_dir = Path(adj_shard_dir)

    lg = bs.login()
    if lg.error_code != "0":
        ok = _safe_bs_relogin(max_retries=3)
        if not ok:
            for c in codes:
                result_queue.put((c, False, f"worker_{worker_id}_login_fail:{lg.error_msg}", 0))
            return

    for code in codes:
        k_file = k_dir / f"{code}.parquet"
        a_file = a_dir / f"{code}.parquet"
        last_err = ""
        success = False
        n_rows = 0

        for attempt in range(1, 4):
            try:
                rs_k = bs.query_history_k_data_plus(
                    code,
                    KLINE_FIELDS,
                    start_date=start_date,
                    end_date=end_date,
                    frequency="d",
                    adjustflag="3",
                )
                dk = _clean_kline_df(_rs_to_df(rs_k))
                if dk.empty:
                    dk = _empty_kline_df()

                rs_a = bs.query_adjust_factor(
                    code=code, start_date="1990-01-01", end_date=end_date
                )
                da = _clean_adj_df(_rs_to_df(rs_a))
                if da.empty:
                    da = _empty_adj_df()

                save_parquet(dk, k_file)
                save_parquet(da, a_file)
                n_rows = len(dk)
                success = True
                time.sleep(0.25)
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:120]}"
                if attempt < 3:
                    _safe_bs_relogin(max_retries=2)

        result_queue.put((code, success, last_err, n_rows))

    try:
        bs.logout()
    except Exception:
        pass


def fetch_daily_kline_and_adj_parallel(
    codes: Sequence[str],
    start_date: str,
    end_date: str,
    shard_dir: Path,
    kline_path: Path,
    adj_path: Path,
    n_workers: int = 6,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, str]]]:
    """多进程分片拉取不复权日线与全历史复权因子（支持单股级断点续传）。"""
    codes_list = sorted(set(codes))
    k_dir = shard_dir / "kline"
    a_dir = shard_dir / "adj"
    k_dir.mkdir(parents=True, exist_ok=True)
    a_dir.mkdir(parents=True, exist_ok=True)

    if force:
        todo_codes = codes_list
    else:
        todo_codes = [
            c
            for c in codes_list
            if not ((k_dir / f"{c}.parquet").exists() and (a_dir / f"{c}.parquet").exists())
        ]

    logger.info(
        f"并发分片拉取准备: 总标的={len(codes_list)}, 已缓存={len(codes_list) - len(todo_codes)}, "
        f"待拉取={len(todo_codes)}, workers={n_workers}"
    )

    failed_records: List[Dict[str, str]] = []
    if todo_codes:
        actual_workers = min(n_workers, len(todo_codes))
        chunks = [todo_codes[i::actual_workers] for i in range(actual_workers)]
        manager = mp.Manager()
        q = manager.Queue()
        procs = []
        t0 = time.time()
        for wid, chunk in enumerate(chunks):
            p = mp.Process(
                target=_fetch_kline_adj_worker,
                args=(wid, chunk, start_date, end_date, str(k_dir), str(a_dir), q),
            )
            p.start()
            procs.append(p)

        done_cnt = 0
        ok_cnt = 0
        total = len(todo_codes)
        while done_cnt < total:
            try:
                code, ok, err, n_rows = q.get(timeout=180)
            except Exception:
                # 防止子进程异常退出导致队列永久等待
                if not any(p.is_alive() for p in procs):
                    logger.warning("所有子进程已退出但队列未收满，提前结束收集")
                    break
                continue
            done_cnt += 1
            if ok:
                ok_cnt += 1
            else:
                failed_records.append({"code": code, "error": err})
                logger.warning(f"股票 {code} 拉取失败: {err}")

            if done_cnt % 50 == 0 or done_cnt == total:
                elapsed = time.time() - t0
                rate = done_cnt / elapsed if elapsed > 0 else 0.0
                eta = (total - done_cnt) / rate if rate > 0 else 0.0
                logger.info(
                    f"日线分片进度: {done_cnt}/{total} (成功={ok_cnt}, 失败={len(failed_records)}), "
                    f"速度={rate:.2f}只/s, 已耗时={elapsed/60:.1f}m, 预计剩余={eta/60:.1f}m"
                )

        for p in procs:
            p.join(timeout=10)

    # 记录失败标的列表
    fail_path = shard_dir / "failed_codes.json"
    fail_path.write_text(json.dumps(failed_records, ensure_ascii=False, indent=2), encoding="utf-8")

    # 合并所有分片（按 codes_list 限定）
    k_frames = []
    a_frames = []
    for c in codes_list:
        kf = k_dir / f"{c}.parquet"
        af = a_dir / f"{c}.parquet"
        if kf.exists():
            df_k = load_parquet(kf)
            if not df_k.empty:
                k_frames.append(df_k)
        if af.exists():
            df_a = load_parquet(af)
            if not df_a.empty:
                a_frames.append(df_a)

    kline_df = (
        pd.concat(k_frames, ignore_index=True)
        .drop_duplicates(subset=["code", "date"])
        .sort_values(["code", "date"])
        .reset_index(drop=True)
        if k_frames
        else _empty_kline_df()
    )
    adj_df = (
        pd.concat(a_frames, ignore_index=True)
        .drop_duplicates(subset=["code", "dividOperateDate"])
        .sort_values(["code", "dividOperateDate"])
        .reset_index(drop=True)
        if a_frames
        else _empty_adj_df()
    )

    save_parquet(kline_df, kline_path)
    save_parquet(adj_df, adj_path)
    logger.info(
        f"日线合并完成: {len(kline_df)} 行 ({kline_df['code'].nunique()} 只); "
        f"复权因子合并完成: {len(adj_df)} 行; 失败={len(failed_records)} 只"
    )
    return kline_df, adj_df, failed_records


def _code6_to_bs(code6: str) -> str:
    s = str(code6).strip().zfill(6)
    if s.startswith("6"):
        return f"sh.{s}"
    if s.startswith(("0", "3")):
        return f"sz.{s}"
    if s.startswith(("8", "4", "9")):
        return f"bj.{s}"
    return s


def fetch_quarterly_financials_em(
    codes: Sequence[str],
    quarters: Sequence[str],
    shard_dir: Path,
    save_path: Path,
    force: bool = False,
) -> pd.DataFrame:
    """使用 AKShare 东财业绩报表批量接口按季度拉取全 A 财报并映射为统一 schema。

    重要防泄漏说明：东财 `最新公告日期` 会被次年比较期财报覆盖，因此 `pubDate` 显式置 NaT，
    强制由下游 `factors.py` 采用保守法定披露截止日对齐（Q1->04-30, Q2->08-31, Q3->10-31, Q4->次年04-30）。
    """
    codes_set = set(codes)
    q_dir = shard_dir / "financials_em"
    q_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for q in tqdm(list(quarters), desc="AKShare批量拉取季报"):
        qf = q_dir / f"{q}.parquet"
        raw_df = None
        if qf.exists() and not force:
            raw_df = load_parquet(qf)
        else:
            last_err = None
            for attempt in range(1, 4):
                try:
                    raw_df = ak.stock_yjbb_em(date=q)
                    if raw_df is not None and not raw_df.empty:
                        save_parquet(raw_df, qf)
                        time.sleep(0.5)
                        break
                except Exception as e:
                    last_err = e
                    logger.warning(f"季报 {q} 拉取失败 (第 {attempt} 次): {type(e).__name__}: {str(e)[:100]}")
                    time.sleep(2.0 * attempt)
            if raw_df is None or raw_df.empty:
                logger.error(f"季报 {q} 最终失败: {last_err}")
                continue

        df = raw_df.copy()
        df["code"] = df["股票代码"].astype(str).apply(_code6_to_bs)
        df = df[df["code"].isin(codes_set)].copy()
        if df.empty:
            continue

        # 计算每行关键非空数，去重时保留字段最全的一行
        key_cols = ["净资产收益率", "净利润-净利润", "净利润-同比增长", "每股收益"]
        avail_keys = [c for c in key_cols if c in df.columns]
        df["_non_null_cnt"] = df[avail_keys].notna().sum(axis=1)
        df = (
            df.sort_values(["code", "_non_null_cnt"], ascending=[True, False])
            .drop_duplicates(subset=["code"], keep="first")
            .copy()
        )

        stat_dt = pd.Timestamp(q)
        yoy = pd.to_numeric(df.get("净利润-同比增长"), errors="coerce") / 100.0
        roe = pd.to_numeric(df.get("净资产收益率"), errors="coerce") / 100.0
        out = pd.DataFrame(
            {
                "code": df["code"].astype(str),
                "statDate": stat_dt,
                # 显式置 NaT，杜绝东财次年比较期覆盖公告日导致的断档/前视偏差
                "pubDate": pd.NaT,
                "em_latest_pubDate": pd.to_datetime(df.get("最新公告日期"), errors="coerce"),
                "roeAvg": roe,
                "netProfit": pd.to_numeric(df.get("净利润-净利润"), errors="coerce"),
                "YOYPNI": yoy,
                "YOYNI": yoy,
                "epsTTM": pd.to_numeric(df.get("每股收益"), errors="coerce"),
                "query_year": stat_dt.year,
                "query_quarter": (stat_dt.month - 1) // 3 + 1,
            }
        )
        frames.append(out)

    if frames:
        fin_df = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates(subset=["code", "statDate"])
            .sort_values(["code", "statDate"])
            .reset_index(drop=True)
        )
        fin_df["pubDate"] = pd.to_datetime(fin_df["pubDate"], errors="coerce")
        fin_df["statDate"] = pd.to_datetime(fin_df["statDate"], errors="coerce")
    else:
        fin_df = pd.DataFrame(
            columns=[
                "code", "statDate", "pubDate", "em_latest_pubDate",
                "roeAvg", "netProfit", "YOYPNI", "YOYNI", "epsTTM",
                "query_year", "query_quarter",
            ]
        )

    save_parquet(fin_df, save_path)
    logger.info(
        f"AKShare 批量季报已保存: {save_path} ({len(fin_df)} 行, "
        f"{fin_df['code'].nunique()} 只, {fin_df['statDate'].nunique()} 季)"
    )
    return fin_df


def crosscheck_em_vs_bs_financials(
    em_fin_df: pd.DataFrame,
    bs_mvp_fin_path: Path,
) -> Dict[str, object]:
    """用 Phase 1 缓存的 Baostock MVP 季报与 AKShare 批量季报做跨源口径交叉校验。"""
    if not bs_mvp_fin_path.exists() or em_fin_df.empty:
        return {"available": False, "reason": "缺少 Baostock MVP 季报缓存或 EM 季报为空"}

    bs_df = load_parquet(bs_mvp_fin_path).copy()
    bs_df["statDate"] = pd.to_datetime(bs_df["statDate"], errors="coerce")
    em_df = em_fin_df.copy()
    em_df["statDate"] = pd.to_datetime(em_df["statDate"], errors="coerce")

    merged = pd.merge(
        bs_df[["code", "statDate", "roeAvg", "YOYPNI", "YOYNI"]],
        em_df[["code", "statDate", "roeAvg", "YOYPNI", "YOYNI"]],
        on=["code", "statDate"],
        how="inner",
        suffixes=("_bs", "_em"),
    )

    res: Dict[str, object] = {
        "available": True,
        "n_bs_rows": int(len(bs_df)),
        "n_matched_rows": int(len(merged)),
        "match_ratio": float(len(merged) / len(bs_df)) if len(bs_df) > 0 else 0.0,
    }
    for col_bs, col_em, key in [
        ("roeAvg_bs", "roeAvg_em", "roe"),
        ("YOYPNI_bs", "YOYPNI_em", "yoy_pni"),
        ("YOYNI_bs", "YOYNI_em", "yoy_ni"),
    ]:
        sub = merged[[col_bs, col_em]].dropna()
        if len(sub) >= 10:
            corr, _ = stats.spearmanr(sub[col_bs], sub[col_em])
            res[f"{key}_spearman"] = float(corr)
            res[f"{key}_n"] = int(len(sub))
            res[f"{key}_median_abs_diff"] = float((sub[col_bs] - sub[col_em]).abs().median())
        else:
            res[f"{key}_spearman"] = np.nan
            res[f"{key}_n"] = int(len(sub))

    logger.info(
        f"AKShare vs Baostock 季报交叉校验: matched={res['n_matched_rows']}/{res['n_bs_rows']} "
        f"({res['match_ratio']*100:.1f}%), ROE_spearman={res.get('roe_spearman', float('nan')):.4f}, "
        f"YOYPNI_spearman={res.get('yoy_pni_spearman', float('nan')):.4f}"
    )
    return res


def fetch_mvp_bundle(profile_cfg: Dict, profile_name: str = "mvp", force: bool = False) -> Dict[str, Path]:
    """一键拉取并缓存 MVP 全部原始数据。"""
    raw_dir = get_raw_dir(profile_name)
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

    cons_df = fetch_zz500_constituents(
        profile_cfg["constituent_dates"], paths["constituents"], force=force
    )
    selected_codes = select_mvp_stocks(cons_df, n_stocks=profile_cfg["n_stocks"])
    logger.info(f"MVP 选定 {len(selected_codes)} 只股票: {selected_codes}")

    fetch_stock_basic_and_industry(
        selected_codes, paths["basic"], paths["industry"], force=force
    )
    fetch_daily_kline_and_adj(
        selected_codes,
        profile_cfg["start_date"],
        profile_cfg["end_date"],
        paths["kline"],
        paths["adj"],
        force=force,
    )
    fetch_quarterly_financials(
        selected_codes,
        profile_cfg["fin_years"],
        paths["financials"],
        force=force,
    )
    fetch_benchmarks(
        profile_cfg["start_date"], profile_cfg["end_date"], paths["benchmarks"], force=force
    )
    fetch_macro_data(paths["macro"], force=force)
    return paths
