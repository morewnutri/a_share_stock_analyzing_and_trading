"""基于原七表的收盘形态与评分，所有涨跌幅按百分数记录。"""
import numpy as np
import pandas as pd

MIN_HISTORY_BARS = 120
PRE_VOLUME_RATIO_BONUS_THRESHOLD = 1.5
PRE_VOLUME_RATIO_BONUS_SCORE = 12

# 突破/趋势阶段量能评分阈值；不是硬过滤
TREND_VOLUME_RATIO_BONUS_THRESHOLD = 1.2
TREND_VOLUME_RATIO_STRONG_THRESHOLD = 2.0

# “1.5倍”= 比前三天均值多50%；达到2倍可视为更强信号。
# 这里用成交量/换手率二选一触发，避免换手率数据源缺失导致漏选。
# -------------------------
LOW_LOOKBACK_DAYS = 60                     # 低位评估窗口（含当天）
LOW_MAX_DISTANCE_TO_60D_LOW_PCT = 12.0    # 收盘价至60日最低价涨幅 <= 12%
LOW_MAX_RANGE_POSITION = 0.30             # 收盘价位于60日最高/最低区间下方30%
LOW_PRIOR_MEAN_DAYS = 3                    # 前3个交易日，不包括今天
LOW_SPIKE_RATIO_THRESHOLD = 1.5           # 今日量或换手/前3日均值 >= 1.5
LOW_SPIKE_STRONG_RATIO = 2.0              # 评分用的强放大参考线
LOW_MIN_PRICE_RISE_PCT = 0.0              # 需要真上涨（>0%）
LOW_MAX_PRICE_RISE_PCT = 4.0              # 小幅上涨，日涨幅不超过4%
LOW_MIN_AMPLIFICATION_TO_PRICE_MULTIPLE = 15.0

BENCHMARK_MODE = "exchange"             # "exchange" / "csi300"
DEFENSE_MATCH_LAST_N_DAYS = 25           # 最新25个指数交易日必须有股票K线，避免停牌导致错位
DEFENSE_REQUIRED_INDEX_DOWN_DAYS = 3    # 近10个交易日指数至少3天下跌
DEFENSE_INDEX_MAX_RETURN_5D_PCT = -1.0  # 指数5日跌幅<=-1%，或10日<=-2%
DEFENSE_INDEX_MAX_RETURN_10D_PCT = -2.0
DEFENSE_MIN_EXCESS_5D_PCT = 1.0         # 股票涨幅 - 指数涨幅（百分点）
DEFENSE_MIN_EXCESS_10D_PCT = 3.0
DEFENSE_MIN_STOCK_RETURN_10D_PCT = -3.0  # 股票10日最多跌3%，避免把普通弱势股当强势
DEFENSE_MIN_DOWN_DAY_WIN_RATE = 0.60     # 指数下跌日中跑赢指数的比例>=60%
DEFENSE_MIN_DOWN_DAY_AVG_EXCESS_PCT = 0.0
DEFENSE_EMA_SHORT = 5
DEFENSE_EMA_LONG = 10
DEFENSE_SCORE_CAP_EXCESS_10D = 12.0     # 35分封顶位置
DEFENSE_SCORE_CAP_EXCESS_5D = 8.0       # 20分封顶位置
DEFENSE_SCORE_CAP_DOWN_AVG = 2.0        # 指数下跌日的日均超额收益达到2个百分点，15分封顶

DEFENSE_SCORE_CAP_DD_ADVANTAGE = 8.0    # 10日最大回撤优势8个百分点，10分封顶

BULL_MA_PERIODS = (5, 10, 20, 30)
BULL_DAILY_RISE_CAP_PCT = {5: 0.60, 10: 0.40, 20: 0.25, 30: 0.15}
BULL_SLOPE5_CAP_PCT = {5: 0.60, 10: 0.40, 20: 0.25, 30: 0.15}
BULL_SPACING_CAP_PCT = {(5, 10): 3.0, (10, 20): 5.0, (20, 30): 6.0}
COMBO_DEFENSE_WEIGHT = 0.60
COMBO_BULL_WEIGHT = 0.40

INDEX_DEFINITIONS = {
    "sh": {"name": "上证指数", "baostock": "sh.000001"},
    "sz": {"name": "深证成指", "baostock": "sz.399001"},
    "csi300": {"name": "沪深300", "baostock": "sh.000300"},
}


def safe_float(x, default=np.nan):
    try:
        if x is None:
            return default
        if isinstance(x, str):
            x = x.replace(",", "").replace("%", "").strip()
            if x == "":
                return default
        return float(x)
    except Exception:
        return default


def calc_macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd = (dif - dea) * 2
    return dif, dea, macd


def slope_n(series: pd.Series, n: int = 5) -> float:
    s = series.dropna()
    if len(s) < n:
        return np.nan
    y = s.iloc[-n:].values.astype(float)
    x = np.arange(len(y))
    try:
        return round(float(np.polyfit(x, y, 1)[0]), 12)
    except Exception:
        return np.nan


def max_drawdown_from_high(close: pd.Series, lookback: int = 20) -> float:
    s = close.dropna()
    if len(s) < lookback:
        return np.nan
    recent = s.iloc[-lookback:]
    high = recent.max()
    last = recent.iloc[-1]
    if high == 0:
        return np.nan
    return (last / high - 1.0) * 100


def compute_indicators(hist: pd.DataFrame) -> pd.DataFrame:
    df = hist.copy().sort_values("date").reset_index(drop=True)

    for n in [5, 10, 20, 30]:
        df[f"ma{n}"] = df["close"].rolling(n).mean().round(9)

    for n in [5, 10, 20]:
        df[f"vma{n}"] = df["volume"].shift(1).rolling(n).mean().round(9)

    if "turnover" not in df.columns:
        df["turnover"] = np.nan
    df["turnover_ma20"] = pd.to_numeric(df["turnover"], errors="coerce").shift(1).rolling(20).mean()

    df["dif"], df["dea"], df["macd"] = calc_macd(df["close"])

    # 前高排除当天。
    df["high_20"] = df["high"].rolling(20).max()
    df["low_20"] = df["low"].rolling(20).min()
    df["prev_high_20"] = df["high"].shift(1).rolling(20).max()
    df["breakout_prev_high_20"] = (df["close"] > df["prev_high_20"]).astype(int)
    df["is_new_high_20"] = (df["close"] >= df["high_20"] * 0.999).astype(int)

    # 60日低位：同时要求离最低价不远，并处在60日振幅区间的低端。
    df["low_60"] = df["low"].rolling(LOW_LOOKBACK_DAYS).min()
    df["high_60"] = df["high"].rolling(LOW_LOOKBACK_DAYS).max()
    low_range = df["high_60"] - df["low_60"]
    df["low_60_distance_pct"] = np.where(
        df["low_60"] > 0, (df["close"] / df["low_60"] - 1.0) * 100.0, np.nan
    )
    df["low_60_range_position"] = np.where(
        low_range > 0, (df["close"] - df["low_60"]) / low_range, np.nan
    )

    # 当日涨幅统一由前复权收盘价计算；不依赖接口提供的涨跌幅。
    prev_close = df["close"].shift(1)
    df["low_price_rise_pct"] = np.where(
        prev_close > 0, (df["close"] / prev_close - 1.0) * 100.0, np.nan
    )

    vol = pd.to_numeric(df["volume"], errors="coerce")
    turn = pd.to_numeric(df["turnover"], errors="coerce")
    # 三日均值中的3天都必须有有效的正数，不能用缺失数据把均值压低。
    df["low_prev3_volume_mean"] = vol.where(vol > 0).shift(1).rolling(
        LOW_PRIOR_MEAN_DAYS, min_periods=LOW_PRIOR_MEAN_DAYS
    ).mean()
    df["low_prev3_turnover_mean"] = turn.where(turn > 0).shift(1).rolling(
        LOW_PRIOR_MEAN_DAYS, min_periods=LOW_PRIOR_MEAN_DAYS
    ).mean()
    df["low_volume_ratio_3d"] = vol / df["low_prev3_volume_mean"]
    df["low_turnover_ratio_3d"] = turn / df["low_prev3_turnover_mean"]
    df["low_volume_ratio_3d"] = df["low_volume_ratio_3d"].replace([np.inf, -np.inf], np.nan)
    df["low_turnover_ratio_3d"] = df["low_turnover_ratio_3d"].replace([np.inf, -np.inf], np.nan)

    # “量/换手涨幅”采用相对前3日均值的增长百分比，不能将1.5倍误读为涨150%。
    df["low_volume_expansion_pct"] = (df["low_volume_ratio_3d"] - 1.0) * 100.0
    df["low_turnover_expansion_pct"] = (df["low_turnover_ratio_3d"] - 1.0) * 100.0
    df["low_max_expansion_pct"] = df[[
        "low_volume_expansion_pct", "low_turnover_expansion_pct"
    ]].max(axis=1)
    df["low_amplification_price_multiple"] = np.where(
        df["low_price_rise_pct"] > 0,
        df["low_max_expansion_pct"] / df["low_price_rise_pct"],
        np.nan,
    )
    return df


def summarize_last_row(ind_df: pd.DataFrame, code: str, name: str, source: str, turnover_source: str = "unknown") -> dict:
    last = ind_df.iloc[-1]
    close = safe_float(last.get("close"))
    high_20 = safe_float(last.get("high_20"))
    volume = safe_float(last.get("volume"))
    vma20 = safe_float(last.get("vma20"))
    turnover = safe_float(last.get("turnover"))
    turnover_ma20 = safe_float(last.get("turnover_ma20"))

    dist_to_high20 = (close / high_20 - 1) * 100 if pd.notna(high_20) and high_20 != 0 else np.nan
    vol_ratio_20 = volume / vma20 if pd.notna(vma20) and vma20 != 0 else np.nan
    turnover_ratio_20 = turnover / turnover_ma20 if pd.notna(turnover_ma20) and turnover_ma20 != 0 else np.nan

    volume_ratio_ge_1_5 = int(pd.notna(vol_ratio_20) and vol_ratio_20 >= PRE_VOLUME_RATIO_BONUS_THRESHOLD)
    pre_volume_bonus = PRE_VOLUME_RATIO_BONUS_SCORE if volume_ratio_ge_1_5 else 0

    prev_high_20 = safe_float(last.get("prev_high_20"))


    summary = {
        "code": code,
        "name": name,
        "source": source,
        "date": pd.to_datetime(last["date"]).strftime("%Y-%m-%d"),
        "close": close,
        "pct_chg": safe_float(last.get("pct_chg")),
        "turnover": turnover,
        "turnover_source": turnover_source,
        "ma5": safe_float(last.get("ma5")),
        "ma10": safe_float(last.get("ma10")),
        "ma20": safe_float(last.get("ma20")),
        "ma30": safe_float(last.get("ma30")),
        "dif": safe_float(last.get("dif")),
        "dea": safe_float(last.get("dea")),
        "macd": safe_float(last.get("macd")),
        "volume": volume,
        "vma20": vma20,
        "vol_ratio_20": vol_ratio_20,
        "volume_ratio_ge_1_5": volume_ratio_ge_1_5,
        "pre_volume_bonus": pre_volume_bonus,
        "turnover_ma20": turnover_ma20,
        "turnover_ratio_20": turnover_ratio_20,
        "prev_high_20": prev_high_20,
        "breakout_prev_high_20": int(last.get("breakout_prev_high_20", 0)),
        "high_20": high_20,
        "dist_to_high20_pct": dist_to_high20,  # 仅审计展示，不参与三个模型筛选/评分
        "is_new_high_20": int(last.get("is_new_high_20", 0)),
        "ma20_slope_5": slope_n(ind_df["ma20"], 5),
        "ma30_slope_5": slope_n(ind_df["ma30"], 5),
        "close_slope_5": slope_n(ind_df["close"], 5),
        "drawdown_from_20d_high_pct": max_drawdown_from_high(ind_df["close"], 20),  # 仅审计展示
        "bars": len(ind_df),
        "low_60": safe_float(last.get("low_60")),
        "high_60": safe_float(last.get("high_60")),
        "low_60_distance_pct": safe_float(last.get("low_60_distance_pct")),
        "low_60_range_position": safe_float(last.get("low_60_range_position")),
        "low_price_rise_pct": safe_float(last.get("low_price_rise_pct")),
        "low_prev3_volume_mean": safe_float(last.get("low_prev3_volume_mean")),
        "low_prev3_turnover_mean": safe_float(last.get("low_prev3_turnover_mean")),
        "low_volume_ratio_3d": safe_float(last.get("low_volume_ratio_3d")),
        "low_turnover_ratio_3d": safe_float(last.get("low_turnover_ratio_3d")),
        "low_volume_expansion_pct": safe_float(last.get("low_volume_expansion_pct")),
        "low_turnover_expansion_pct": safe_float(last.get("low_turnover_expansion_pct")),
        "low_max_expansion_pct": safe_float(last.get("low_max_expansion_pct")),
        "low_amplification_price_multiple": safe_float(last.get("low_amplification_price_multiple")),
    }


    summary["close_gt_ma20"] = int(summary["close"] > summary["ma20"]) if pd.notna(summary["ma20"]) else 0
    summary["close_gt_ma30"] = int(summary["close"] > summary["ma30"]) if pd.notna(summary["ma30"]) else 0
    summary["ma5_gt_ma10"] = int(summary["ma5"] > summary["ma10"]) if pd.notna(summary["ma5"]) and pd.notna(summary["ma10"]) else 0
    summary["ma10_gt_ma20"] = int(summary["ma10"] > summary["ma20"]) if pd.notna(summary["ma10"]) and pd.notna(summary["ma20"]) else 0
    summary["ma20_gt_ma30"] = int(summary["ma20"] > summary["ma30"]) if pd.notna(summary["ma20"]) and pd.notna(summary["ma30"]) else 0
    summary["dif_gt_dea"] = int(summary["dif"] > summary["dea"]) if pd.notna(summary["dif"]) and pd.notna(summary["dea"]) else 0
    summary["dif_gt_0"] = int(summary["dif"] > 0) if pd.notna(summary["dif"]) else 0
    summary["macd_gt_0"] = int(summary["macd"] > 0) if pd.notna(summary["macd"]) else 0
    return summary


def compute_bull_ma_metrics(ind_df: pd.DataFrame) -> dict:
    last = ind_df.iloc[-1]
    prev = ind_df.iloc[-2] if len(ind_df) >= 2 else None
    metrics = {}
    for n in BULL_MA_PERIODS:
        ma_key = f"ma{n}"
        ma_today = safe_float(last.get(ma_key))
        ma_yesterday = safe_float(prev.get(ma_key)) if prev is not None else np.nan
        daily_pct = (
            (ma_today / ma_yesterday - 1.0) * 100.0
            if pd.notna(ma_today) and pd.notna(ma_yesterday) and ma_yesterday > 0
            else np.nan
        )
        slope = slope_n(ind_df[ma_key], 5)
        slope_pct = (slope / ma_today * 100.0) if pd.notna(slope) and pd.notna(ma_today) and ma_today > 0 else np.nan
        metrics[f"bull_ma{n}_prev"] = ma_yesterday
        metrics[f"bull_ma{n}_daily_rise_pct"] = daily_pct
        metrics[f"bull_ma{n}_slope5_pct"] = slope_pct
    for left, right in ((5, 10), (10, 20), (20, 30)):
        v1 = safe_float(last.get(f"ma{left}"))
        v2 = safe_float(last.get(f"ma{right}"))
        metrics[f"bull_gap_{left}_{right}_pct"] = (
            (v1 / v2 - 1.0) * 100.0 if pd.notna(v1) and pd.notna(v2) and v2 > 0 else np.nan
        )
    return metrics


def _trend_volume_score(row: pd.Series) -> float:
    vr = safe_float(row.get("vol_ratio_20"), np.nan)
    if pd.isna(vr):
        return 0.0
    if vr >= TREND_VOLUME_RATIO_STRONG_THRESHOLD:
        return 15.0
    if vr >= TREND_VOLUME_RATIO_BONUS_THRESHOLD:
        return 10.0
    return 0.0


def score_pre_breakout(row: pd.Series) -> float:
    """预启动：通过技术硬条件后，按短周期改善和量能排序。"""
    score = 0.0

    if row.get("ma5_gt_ma10", 0):
        score += 6
    if row.get("ma10_gt_ma20", 0):
        score += 8
    if pd.notna(row.get("ma30_slope_5")) and row["ma30_slope_5"] > 0:
        score += 8
    if pd.notna(row.get("close_slope_5")) and row["close_slope_5"] > 0:
        score += 6

    score += safe_float(row.get("pre_volume_bonus"), 0.0)

    return round(score, 2)


def score_breakout_start(row: pd.Series) -> float:
    """突破启动：已突破20日前高，但允许MA20尚未上穿MA30。"""
    score = 0.0
    if row.get("ma5_gt_ma10", 0):
        score += 8
    if row.get("ma10_gt_ma20", 0):
        score += 8
    if row.get("ma20_gt_ma30", 0):
        score += 10
    if pd.notna(row.get("ma30_slope_5")) and row["ma30_slope_5"] > 0:
        score += 8
    if pd.notna(row.get("close_slope_5")) and row["close_slope_5"] > 0:
        score += 8

    score += _trend_volume_score(row)
    return round(score, 2)


def score_uptrend(row: pd.Series) -> float:
    """已启动/成熟趋势：MA10>MA20>MA30且DIF>DEA、DIF>0；突破仅评分。"""
    score = 0.0
    if row.get("ma5_gt_ma10", 0):
        score += 10
    if pd.notna(row.get("ma20_slope_5")) and row["ma20_slope_5"] > 0:
        score += 10
    if pd.notna(row.get("ma30_slope_5")) and row["ma30_slope_5"] > 0:
        score += 8
    if pd.notna(row.get("close_slope_5")) and row["close_slope_5"] > 0:
        score += 8
    if row.get("breakout_prev_high_20", 0):
        score += 12

    score += _trend_volume_score(row)
    return round(score, 2)


def _join_fail_reasons(row: pd.Series, checks) -> str:
    failed = []
    for label, fn in checks:
        if not fn(row):
            failed.append(label)
    return "|".join(failed)


def _pre_fail_reason(row: pd.Series) -> str:

    return _join_fail_reasons(row, [
        ("BARS_LT_MIN", lambda r: r["bars"] >= MIN_HISTORY_BARS),
        ("CLOSE_LE_MA20", lambda r: r["close_gt_ma20"] == 1),
        ("CLOSE_LE_MA30", lambda r: r["close_gt_ma30"] == 1),
        ("MA20_SLOPE_NONPOS", lambda r: pd.notna(r["ma20_slope_5"]) and r["ma20_slope_5"] > 0),
        ("DIF_LE_DEA", lambda r: r["dif_gt_dea"] == 1),
    ])


def _breakout_fail_reason(row: pd.Series) -> str:
    return _join_fail_reasons(row, [
        ("BARS_LT_MIN", lambda r: r["bars"] >= MIN_HISTORY_BARS),
        ("CLOSE_LE_MA20", lambda r: r["close_gt_ma20"] == 1),
        ("CLOSE_LE_MA30", lambda r: r["close_gt_ma30"] == 1),
        ("MA20_SLOPE_NONPOS", lambda r: pd.notna(r["ma20_slope_5"]) and r["ma20_slope_5"] > 0),
        ("DIF_LE_DEA", lambda r: r["dif_gt_dea"] == 1),
        ("DIF_LE_ZERO", lambda r: r["dif_gt_0"] == 1),
        ("NO_20D_BREAKOUT", lambda r: r["breakout_prev_high_20"] == 1),
    ])


def _uptrend_fail_reason(row: pd.Series) -> str:
    return _join_fail_reasons(row, [
        ("BARS_LT_MIN", lambda r: r["bars"] >= MIN_HISTORY_BARS),
        ("CLOSE_LE_MA20", lambda r: r["close_gt_ma20"] == 1),
        ("CLOSE_LE_MA30", lambda r: r["close_gt_ma30"] == 1),
        ("MA10_LE_MA20", lambda r: r["ma10_gt_ma20"] == 1),
        ("MA20_LE_MA30", lambda r: r["ma20_gt_ma30"] == 1),
        ("DIF_LE_DEA", lambda r: r["dif_gt_dea"] == 1),
        ("DIF_LE_ZERO", lambda r: r["dif_gt_0"] == 1),
    ])


# =========================


def score_low_volume_spike(row: pd.Series) -> float:
    """低位越低、量或换手中较强者越大，得分越高。"""
    vr = safe_float(row.get("low_volume_ratio_3d"), np.nan)
    tr = safe_float(row.get("low_turnover_ratio_3d"), np.nan)
    ratios = [r for r in (vr, tr) if pd.notna(r) and r > 0]
    biggest = max(ratios) if ratios else 0.0
    pos = safe_float(row.get("low_60_range_position"), np.nan)

    score = min(max(biggest - 1.0, 0.0) * 42.0, 84.0)
    if biggest >= LOW_SPIKE_STRONG_RATIO:
        score += 8.0  # 达到2倍额外加分，但不提高1.5倍的入选门槛
    if pd.notna(pos) and 0 <= pos <= 1:
        score += 25.0 * (1.0 - pos)
    return round(score, 2)


def _low_spike_fail_reason(row: pd.Series) -> str:
    vr = safe_float(row.get("low_volume_ratio_3d"), np.nan)
    tr = safe_float(row.get("low_turnover_ratio_3d"), np.nan)
    return _join_fail_reasons(row, [
        ("BARS_LT_MIN", lambda r: r["bars"] >= MIN_HISTORY_BARS),
        ("NOT_60D_LOW_ZONE", lambda r: 0 <= safe_float(r.get("low_60_distance_pct")) <= LOW_MAX_DISTANCE_TO_60D_LOW_PCT + 1e-9),
        ("NOT_BOTTOM_30PCT_RANGE", lambda r: 0 <= safe_float(r.get("low_60_range_position")) <= LOW_MAX_RANGE_POSITION + 1e-9),
        ("GAIN_NOT_SMALL_POSITIVE", lambda r: LOW_MIN_PRICE_RISE_PCT < safe_float(r.get("low_price_rise_pct")) <= LOW_MAX_PRICE_RISE_PCT + 1e-9),
        ("NO_VOLUME_OR_TURNOVER_SPIKE", lambda r: (pd.notna(vr) and vr >= LOW_SPIKE_RATIO_THRESHOLD) or (pd.notna(tr) and tr >= LOW_SPIKE_RATIO_THRESHOLD)),
        ("PRICE_VOLUME_NOT_DIVERGENT", lambda r: safe_float(r.get("low_amplification_price_multiple")) >= LOW_MIN_AMPLIFICATION_TO_PRICE_MULTIPLE - 1e-9),
    ])


def _benchmark_key_for_code(code: str) -> str:
    if BENCHMARK_MODE == "csi300":
        return "csi300"
    return "sh" if str(code).zfill(6).startswith(("600", "601", "603", "605")) else "sz"


def _calc_drawdown_10(prices: pd.Series) -> float:
    prices = pd.to_numeric(prices, errors="coerce")
    peak = prices.cummax()
    return float(((prices / peak - 1.0) * 100.0).min())


def compute_relative_defense_metrics(ind_df: pd.DataFrame, code: str, benchmark_histories: dict) -> dict:
    key = _benchmark_key_for_code(code)
    idx = benchmark_histories.get(key, pd.DataFrame())
    fields = {
        "defense_benchmark_key": key,
        "defense_benchmark_name": INDEX_DEFINITIONS[key]["name"],
        "defense_data_status": "BENCHMARK_UNAVAILABLE",
        "defense_benchmark_date": "",
        "defense_index_pullback": 0,
        "defense_index_5d_pct": np.nan,
        "defense_index_10d_pct": np.nan,
        "defense_index_ema5": np.nan,
        "defense_index_ema10": np.nan,
        "defense_index_close": np.nan,
        "defense_index_down_days_10d": 0,
        "defense_stock_5d_pct": np.nan,
        "defense_stock_10d_pct": np.nan,
        "defense_excess_5d_pct": np.nan,
        "defense_excess_10d_pct": np.nan,
        "defense_stock_ema10": np.nan,
        "defense_rs_ema5": np.nan,
        "defense_rs_ema10": np.nan,
        "defense_rs_ema_gap_pct": np.nan,
        "defense_rs_change_5d_pct": np.nan,
        "defense_down_day_win_rate": np.nan,
        "defense_down_day_avg_excess_pct": np.nan,
        "defense_stock_mdd_10d_pct": np.nan,
        "defense_index_mdd_10d_pct": np.nan,
        "defense_mdd_advantage_pct": np.nan,
    }
    if idx is None or idx.empty or len(idx) < 40:
        return fields
    fields["defense_benchmark_date"] = str(pd.to_datetime(idx.iloc[-1]["date"]).date())
    stock = ind_df[["date", "close"]].copy()
    stock["date"] = pd.to_datetime(stock["date"]).dt.normalize()
    latest_stock_date = stock["date"].iloc[-1]
    latest_index_date = pd.to_datetime(idx["date"]).iloc[-1].normalize()
    if latest_stock_date != latest_index_date:
        fields["defense_data_status"] = "LATEST_DATE_MISMATCH"
        return fields
    idx_date_tail = pd.to_datetime(idx["date"]).iloc[-DEFENSE_MATCH_LAST_N_DAYS:].tolist()
    stock_dates = set(stock["date"].tolist())
    if len(idx_date_tail) < DEFENSE_MATCH_LAST_N_DAYS or any(day not in stock_dates for day in idx_date_tail):
        fields["defense_data_status"] = "MISSING_RECENT_TRADING_DAYS"
        return fields
    paired = stock.rename(columns={"close": "stock_close"}).merge(
        idx.rename(columns={"close": "index_close"}), on="date", how="inner",
    ).sort_values("date").reset_index(drop=True)
    if len(paired) < 35:
        fields["defense_data_status"] = "TOO_FEW_ALIGNED_BARS"
        return fields

    sc = paired["stock_close"].astype(float)
    ic = paired["index_close"].astype(float)
    if not (np.isfinite(sc.iloc[-11:]).all() and np.isfinite(ic.iloc[-11:]).all()):
        fields["defense_data_status"] = "BAD_PRICE_DATA"
        return fields

    # 指数趋势使用完整指数交易序列计算，避免股票历史停牌影响指数EMA。
    full_idx_close = idx["close"].astype(float)
    idx_ema5 = float(full_idx_close.ewm(span=DEFENSE_EMA_SHORT, adjust=False).mean().iloc[-1])
    idx_ema10 = float(full_idx_close.ewm(span=DEFENSE_EMA_LONG, adjust=False).mean().iloc[-1])
    idx_ret5 = float((full_idx_close.iloc[-1] / full_idx_close.iloc[-6] - 1.0) * 100.0)
    idx_ret10 = float((full_idx_close.iloc[-1] / full_idx_close.iloc[-11] - 1.0) * 100.0)
    index_pullback = bool(
        full_idx_close.iloc[-1] < idx_ema10 and idx_ema5 < idx_ema10 and
        (idx_ret5 <= DEFENSE_INDEX_MAX_RETURN_5D_PCT or idx_ret10 <= DEFENSE_INDEX_MAX_RETURN_10D_PCT)
    )

    stock_ret5 = float((sc.iloc[-1] / sc.iloc[-6] - 1.0) * 100.0)
    stock_ret10 = float((sc.iloc[-1] / sc.iloc[-11] - 1.0) * 100.0)
    stock_ema10 = float(sc.ewm(span=DEFENSE_EMA_LONG, adjust=False).mean().iloc[-1])
    rs_line = sc / ic
    rs_ema5 = float(rs_line.ewm(span=DEFENSE_EMA_SHORT, adjust=False).mean().iloc[-1])
    rs_ema10 = float(rs_line.ewm(span=DEFENSE_EMA_LONG, adjust=False).mean().iloc[-1])
    rs_gap_pct = (rs_ema5 / rs_ema10 - 1.0) * 100.0 if rs_ema10 > 0 else np.nan
    rs_change5_pct = (rs_line.iloc[-1] / rs_line.iloc[-6] - 1.0) * 100.0

    ret_stock = sc.pct_change().iloc[-10:] * 100.0
    ret_index = ic.pct_change().iloc[-10:] * 100.0
    down_mask = ret_index < 0
    down_days = int(down_mask.sum())
    if down_days:
        down_excess = ret_stock[down_mask] - ret_index[down_mask]
        win_rate = float((down_excess > 0).mean())
        avg_excess = float(down_excess.mean())
    else:
        win_rate, avg_excess = np.nan, np.nan
    stock_mdd = _calc_drawdown_10(sc.iloc[-11:])
    index_mdd = _calc_drawdown_10(ic.iloc[-11:])

    fields.update({
        "defense_data_status": "OK",
        "defense_index_pullback": int(index_pullback),
        "defense_index_5d_pct": idx_ret5,
        "defense_index_10d_pct": idx_ret10,
        "defense_index_ema5": idx_ema5,
        "defense_index_ema10": idx_ema10,
        "defense_index_close": float(full_idx_close.iloc[-1]),
        "defense_index_down_days_10d": down_days,
        "defense_stock_5d_pct": stock_ret5,
        "defense_stock_10d_pct": stock_ret10,
        "defense_excess_5d_pct": stock_ret5 - idx_ret5,
        "defense_excess_10d_pct": stock_ret10 - idx_ret10,
        "defense_stock_ema10": stock_ema10,
        "defense_rs_ema5": rs_ema5,
        "defense_rs_ema10": rs_ema10,
        "defense_rs_ema_gap_pct": rs_gap_pct,
        "defense_rs_change_5d_pct": rs_change5_pct,
        "defense_down_day_win_rate": win_rate,
        "defense_down_day_avg_excess_pct": avg_excess,
        "defense_stock_mdd_10d_pct": stock_mdd,
        "defense_index_mdd_10d_pct": index_mdd,
        "defense_mdd_advantage_pct": stock_mdd - index_mdd,
    })
    return fields


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0)) if pd.notna(x) and np.isfinite(x) else 0.0


def score_relative_defense(row: pd.Series) -> float:
    """有界100分：10日超额35+5日超额20+下跌日35+最大回撤10。"""
    if row.get("defense_data_status") != "OK":
        return 0.0
    ex10 = safe_float(row.get("defense_excess_10d_pct"))
    ex5 = safe_float(row.get("defense_excess_5d_pct"))
    win = safe_float(row.get("defense_down_day_win_rate"))
    avg = safe_float(row.get("defense_down_day_avg_excess_pct"))
    dd = safe_float(row.get("defense_mdd_advantage_pct"))
    points = (
        35.0 * _clip01(ex10 / DEFENSE_SCORE_CAP_EXCESS_10D) +
        20.0 * _clip01(ex5 / DEFENSE_SCORE_CAP_EXCESS_5D) +
        20.0 * _clip01(win) +
        15.0 * _clip01(avg / DEFENSE_SCORE_CAP_DOWN_AVG) +
        10.0 * _clip01(dd / DEFENSE_SCORE_CAP_DD_ADVANTAGE)
    )
    return round(points, 2)


def _relative_defense_fail_reason(row: pd.Series) -> str:
    """缺数据/日历不齐单独标注，不得误判为个股弱势。"""
    if row.get("defense_data_status") != "OK":
        return str(row.get("defense_data_status", "NO_DATA"))
    checks = [
        ("INDEX_NOT_PULLBACK", lambda r: r["defense_index_pullback"] == 1),
        ("INDEX_DOWN_DAYS_LT_MIN", lambda r: r["defense_index_down_days_10d"] >= DEFENSE_REQUIRED_INDEX_DOWN_DAYS),
        ("EXCESS_5D_TOO_LOW", lambda r: safe_float(r["defense_excess_5d_pct"]) >= DEFENSE_MIN_EXCESS_5D_PCT),
        ("EXCESS_10D_TOO_LOW", lambda r: safe_float(r["defense_excess_10d_pct"]) >= DEFENSE_MIN_EXCESS_10D_PCT),
        ("STOCK_10D_TOO_WEAK", lambda r: safe_float(r["defense_stock_10d_pct"]) >= DEFENSE_MIN_STOCK_RETURN_10D_PCT),
        ("STOCK_BELOW_EMA10", lambda r: safe_float(r["close"]) >= safe_float(r["defense_stock_ema10"])),
        ("RS_EMA5_NOT_ABOVE_EMA10", lambda r: safe_float(r["defense_rs_ema_gap_pct"]) > 0),
        ("DOWN_DAY_WINRATE_TOO_LOW", lambda r: safe_float(r["defense_down_day_win_rate"]) >= DEFENSE_MIN_DOWN_DAY_WIN_RATE),
        ("DOWN_DAY_AVG_EXCESS_NEGATIVE", lambda r: safe_float(r["defense_down_day_avg_excess_pct"]) >= DEFENSE_MIN_DOWN_DAY_AVG_EXCESS_PCT),
    ]
    return _join_fail_reasons(row, checks)


def _bull_ma_checks(row: pd.Series) -> list:
    checks = [("INSUFFICIENT_BARS", lambda r: safe_float(r.get("bars"), 0) >= MIN_HISTORY_BARS)]
    for n in BULL_MA_PERIODS:
        checks.append((
            f"MA{n}_NOT_RISING",
            lambda r, n=n: safe_float(r.get(f"bull_ma{n}_daily_rise_pct")) > 0.0,
        ))
    for a, b in ((5, 10), (10, 20), (20, 30)):
        checks.append((
            f"MA{a}_NOT_ABOVE_MA{b}",
            lambda r, a=a, b=b: safe_float(r.get(f"ma{a}")) > safe_float(r.get(f"ma{b}")),
        ))
    return checks


def _bull_ma_fail_reason(row: pd.Series) -> str:
    return _join_fail_reasons(row, _bull_ma_checks(row))


def legacy_strength(row: pd.Series) -> float:
    """最多100分，只使用均线：当日四线涨速40 + 排列间距30 + 5日趋势斜率30。"""
    if row.get("is_bull_ma", 0) != 1:
        return 0.0
    daily = sum(
        10.0 * _clip01(safe_float(row.get(f"bull_ma{n}_daily_rise_pct")) / BULL_DAILY_RISE_CAP_PCT[n])
        for n in BULL_MA_PERIODS
    )
    spacing = sum(
        10.0 * _clip01(safe_float(row.get(f"bull_gap_{a}_{b}_pct")) / BULL_SPACING_CAP_PCT[(a, b)])
        for a, b in ((5, 10), (10, 20), (20, 30))
    )
    momentum = sum(
        7.5 * _clip01(safe_float(row.get(f"bull_ma{n}_slope5_pct")) / BULL_SLOPE5_CAP_PCT[n])
        for n in BULL_MA_PERIODS
    )
    return round(daily + spacing + momentum, 2)

