"""全局配置模块：路径、实验配置档、因子清单与交易约束常量。"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# 实验配置档
PROFILES = {
    "mvp": {
        "start_date": "2020-01-01",
        "end_date": "2024-12-31",
        "panel_start": "2021-07",
        "panel_end": "2024-12",
        "constituent_dates": ["2022-06-30"],
        "n_stocks": 20,
        "fin_years": list(range(2019, 2025)),
    },
    "full": {
        "start_date": "2016-01-01",
        "end_date": "2026-12-21",
        "panel_start": "2018-01",
        "panel_end": "2026-12",
        # 2015-12-31 + 2016-2026 每年 1/5、7/5 半年度调样后快照 + 2026-12-21（共 24 期）
        "constituent_dates": (
            ["2015-12-31"]
            + [
                d
                for y in range(2016, 2027)
                for d in (f"{y}-01-05", f"{y}-07-05")
            ]
            + ["2026-12-21"]
        ),
        "n_stocks": None,
        "fin_years": list(range(2015, 2027)),
        # 2015Q1 ~ 2026Q3 共 47 个季报报告期
        "fin_quarters": [
            f"{y}{q}"
            for y in range(2015, 2027)
            for q in ("0331", "0630", "0930", "1231")
            if not (y == 2026 and q == "1231")
        ],
        "n_workers": 2,
    },
}

# 精选因子清单（21 股票特征 + 4 宏观条件变量）
FACTOR_GROUPS = {
    "liquidity": [
        "std_dolvol",
        "std_turn",
        "ill",
        "zerotrade",
        "turn",
        "atr",
        "dolvol",
    ],
    "momentum_reversal": [
        "mom1m",
        "mom6m",
        "mom12m",
        "maxret",
        "chmom",
    ],
    "risk_volatility": [
        "volatility",
        "idiovol",
        "beta",
    ],
    "valuation_fundamental": [
        "mve",
        "ep",
        "bm",
        "roe",
        "nincr",
        "sp",
    ],
}

STOCK_FACTORS = [
    f
    for group in (
        "liquidity",
        "momentum_reversal",
        "risk_volatility",
        "valuation_fundamental",
    )
    for f in FACTOR_GROUPS[group]
]

MACRO_FACTORS = [
    "macro_infl",
    "macro_m2gr",
    "macro_bm",
    "macro_svar",
]

ALL_FACTORS = STOCK_FACTORS + MACRO_FACTORS

# 交易约束与费率预设（买入费率, 卖出费率）
MIN_LIST_DAYS = 120
COST_PRESETS = {
    "gross": (0.0, 0.0),
    "net_15bps": (0.0005, 0.0010),
    "net_20bps": (0.0005, 0.0015),
}

# 基准指数
BENCHMARK_CODES = {
    "sse": "sh.000001",
    "hs300": "sh.000300",
    "zz500": "sh.000905",
}


def get_raw_dir(profile: str) -> Path:
    path = RAW_DIR / profile
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_processed_dir(profile: str) -> Path:
    path = PROCESSED_DIR / profile
    path.mkdir(parents=True, exist_ok=True)
    return path
