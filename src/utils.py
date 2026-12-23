"""通用工具函数：日志、原子 Parquet 读写、年月计算。"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import List

import pandas as pd


def get_logger(name: str = "quant", level: int = logging.INFO) -> logging.Logger:
    """获取统一格式的控制台 Logger。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def save_parquet(df: pd.DataFrame, path: Path | str) -> Path:
    """原子写入 Parquet 文件，防止中途异常损坏缓存。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False, compression="snappy")
    os.replace(tmp_path, target)
    return target


def load_parquet(path: Path | str) -> pd.DataFrame:
    """读取 Parquet 文件。"""
    return pd.read_parquet(Path(path))


def ym_add(ym_str: str, delta_months: int) -> str:
    """年月字符串加减月份，例如 ym_add('2020-12', 1) == '2021-01'。"""
    year_s, month_s = ym_str.split("-")
    total = int(year_s) * 12 + (int(month_s) - 1) + delta_months
    new_year, new_month0 = divmod(total, 12)
    return f"{new_year:04d}-{new_month0 + 1:02d}"


def ym_diff(ym_end: str, ym_start: str) -> int:
    """计算两个年月字符串之间的月差（ym_end - ym_start）。"""
    y1, m1 = map(int, ym_end.split("-"))
    y0, m0 = map(int, ym_start.split("-"))
    return (y1 - y0) * 12 + (m1 - m0)


def ym_range(start_ym: str, end_ym: str) -> List[str]:
    """生成闭区间 [start_ym, end_ym] 的年月字符串列表。"""
    n = ym_diff(end_ym, start_ym)
    if n < 0:
        return []
    return [ym_add(start_ym, i) for i in range(n + 1)]
