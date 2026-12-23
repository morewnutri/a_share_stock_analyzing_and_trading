"""原七表的加分项。仅供还原旧排序，保留量和换手等相关项的同时计分。"""
import numpy as np
import pandas as pd
from .models import safe_float, _trend_volume_score, _clip01

TREND_TURNOVER_RATIO_BONUS_THRESHOLD = 1.2
TREND_TURNOVER_RATIO_STRONG_THRESHOLD = 1.8
LOW_SPIKE_RATIO_THRESHOLD = 1.5           # 今日量或换手/前3日均值 >= 1.5
LOW_SPIKE_STRONG_RATIO = 2.0              # 评分用的强放大参考线
LOW_MAX_PRICE_RISE_PCT = 4.0              # 小幅上涨，日涨幅不超过4%
DEFENSE_SCORE_CAP_EXCESS_10D = 12.0     # 35分封顶位置
DEFENSE_SCORE_CAP_EXCESS_5D = 8.0       # 20分封顶位置
DEFENSE_SCORE_CAP_DOWN_AVG = 2.0        # 指数下跌日的日均超额收益达到2个百分点，8分封顶
DEFENSE_SCORE_CAP_RS_CHANGE = 6.0       # 5日相对强弱线涨6%，15分封顶
DEFENSE_SCORE_CAP_DD_ADVANTAGE = 8.0    # 10日最大回撤优势8个百分点，10分封顶
CHIP_CONC70_EXCELLENT = 5.0
CHIP_CONC70_GOOD = 7.5
CHIP_CONC70_OK = 10.0


def _trend_turnover_score(row: pd.Series) -> float:
    tr = safe_float(row.get("turnover_ratio_20"), np.nan)
    if pd.isna(tr):
        return 0.0
    if tr >= TREND_TURNOVER_RATIO_STRONG_THRESHOLD:
        return 10.0
    if tr >= TREND_TURNOVER_RATIO_BONUS_THRESHOLD:
        return 6.0
    return 0.0


def _chip_concentration_score(c70) -> float:
    """同花顺口径70%集中度越小越集中；阈值是旧版阈值的一半，保持同一真实带宽含义。"""
    c70 = safe_float(c70, np.nan)
    if pd.isna(c70):
        return 0.0
    if c70 <= CHIP_CONC70_EXCELLENT:
        return 18.0
    if c70 <= CHIP_CONC70_GOOD:
        return 13.0
    if c70 <= CHIP_CONC70_OK:
        return 7.0
    if c70 <= 15.0:
        return 3.0
    return 0.0


def _chip_quality_score(row: pd.Series) -> float:
    """突破启动/已启动共用筹码加分。筹码无效时仅不给分，绝不淘汰股票。"""
    if int(row.get("chip_valid", 0) or 0) != 1:
        return 0.0

    score = 0.0
    win = safe_float(row.get("chip_profit_ratio_pct"), np.nan)
    if pd.notna(win) and win >= 85:
        score += 8

    c85 = safe_float(row.get("chip_cost85"), np.nan)
    if pd.notna(c85) and safe_float(row.get("close"), np.nan) >= c85:
        score += 6

    c50 = safe_float(row.get("chip_avg_cost"), np.nan)
    close = safe_float(row.get("close"), np.nan)
    if pd.notna(c50) and c50 > 0 and pd.notna(close) and close >= c50:
        score += 4

    c70 = safe_float(row.get("chip_concentration70_pct"), np.nan)
    if pd.notna(c70):
        if c70 <= CHIP_CONC70_EXCELLENT:
            score += 8
        elif c70 <= CHIP_CONC70_GOOD:
            score += 6
        elif c70 <= CHIP_CONC70_OK:
            score += 4

    peak_share = safe_float(row.get("chip_peak_band_share_pct"), np.nan)
    if pd.notna(peak_share):
        if peak_share >= 35:
            score += 8
        elif peak_share >= 25:
            score += 4
    return score


def score_pre_breakout(row: pd.Series) -> float:
    """预启动：通过技术硬条件后，按短周期改善、量能/换手和筹码质量排序。"""
    score = 0.0

    if row.get("ma5_gt_ma10", 0):
        score += 6
    if row.get("ma10_gt_ma20", 0):
        score += 8
    if pd.notna(row.get("ma30_slope_5")) and row["ma30_slope_5"] > 0:
        score += 8
    if pd.notna(row.get("close_slope_5")) and row["close_slope_5"] > 0:
        score += 6
    if row.get("macd_gt_0", 0):
        score += 6

    score += safe_float(row.get("pre_volume_bonus"), 0.0)
    score += safe_float(row.get("pre_turnover_bonus"), 0.0)

    # 筹码仅加分；chip_valid=0时整段不给分，不影响入选资格
    if int(row.get("chip_valid", 0) or 0) == 1:
        score += _chip_concentration_score(row.get("chip_concentration70_pct"))

        close = safe_float(row.get("close"), np.nan)
        c50 = safe_float(row.get("chip_avg_cost"), np.nan)
        if pd.notna(close) and pd.notna(c50) and c50 > 0:
            d50 = (close / c50 - 1.0) * 100.0
            if 0 <= d50 <= 8:
                score += 10
            elif -3 <= d50 < 0:
                score += 6
            elif 8 < d50 <= 15:
                score += 5

        dp = safe_float(row.get("chip_peak_distance_pct"), np.nan)
        if pd.notna(dp):
            if 0 <= dp <= 8:
                score += 16
            elif -3 <= dp < 0:
                score += 8
            elif 8 < dp <= 15:
                score += 6

        win = safe_float(row.get("chip_profit_ratio_pct"), np.nan)
        if pd.notna(win):
            if 55 <= win <= 85:
                score += 14
            elif 45 <= win < 55 or 85 < win <= 93:
                score += 7

        peak_share = safe_float(row.get("chip_peak_band_share_pct"), np.nan)
        if pd.notna(peak_share):
            if peak_share >= 35:
                score += 10
            elif peak_share >= 25:
                score += 6

        coverage = safe_float(row.get("chip_coverage_pct"), np.nan)
        if pd.notna(coverage):
            if coverage >= 95:
                score += 6
            elif coverage >= 80:
                score += 3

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
    if row.get("macd_gt_0", 0):
        score += 6

    score += _trend_volume_score(row)
    score += _trend_turnover_score(row)
    score += _chip_quality_score(row)
    return round(score, 2)


def score_uptrend(row: pd.Series) -> float:
    """已启动/成熟趋势：MA10>MA20>MA30且DIF>DEA、DIF>0；突破和筹码仅评分。"""
    score = 0.0
    if row.get("ma5_gt_ma10", 0):
        score += 10
    if pd.notna(row.get("ma20_slope_5")) and row["ma20_slope_5"] > 0:
        score += 10
    if pd.notna(row.get("ma30_slope_5")) and row["ma30_slope_5"] > 0:
        score += 8
    if pd.notna(row.get("close_slope_5")) and row["close_slope_5"] > 0:
        score += 8
    if row.get("macd_gt_0", 0):
        score += 6
    if row.get("breakout_prev_high_20", 0):
        score += 12

    score += _trend_volume_score(row)
    score += _trend_turnover_score(row)
    score += _chip_quality_score(row)
    return round(score, 2)


def score_low_volume_spike(row: pd.Series) -> float:
    """低位越低、放量越强、涨幅越克制，得分越高。"""
    vr = safe_float(row.get("low_volume_ratio_3d"), np.nan)
    tr = safe_float(row.get("low_turnover_ratio_3d"), np.nan)
    ratios = [r for r in (vr, tr) if pd.notna(r) and r > 0]
    biggest = max(ratios) if ratios else 0.0
    pos = safe_float(row.get("low_60_range_position"), np.nan)
    price_gain = safe_float(row.get("low_price_rise_pct"), np.nan)
    diverge = safe_float(row.get("low_amplification_price_multiple"), np.nan)

    score = min(max(biggest - 1.0, 0.0) * 42.0, 84.0)
    if biggest >= LOW_SPIKE_STRONG_RATIO:
        score += 8.0  # 达到2倍额外加分，但不提高1.5倍的入选门槛
    if pd.notna(pos) and 0 <= pos <= 1:
        score += 25.0 * (1.0 - pos)
    if pd.notna(price_gain) and 0 < price_gain <= LOW_MAX_PRICE_RISE_PCT:
        score += 14.0 * (1.0 - price_gain / LOW_MAX_PRICE_RISE_PCT)
    if pd.notna(diverge) and diverge > 0:
        score += min(diverge / 5.0, 12.0)
    if pd.notna(vr) and pd.notna(tr) and vr >= LOW_SPIKE_RATIO_THRESHOLD and tr >= LOW_SPIKE_RATIO_THRESHOLD:
        score += 10.0
    return round(score, 2)


def score_relative_defense(row: pd.Series) -> float:
    """有界100分：10日超额35+5日超额20+下跌日20+RS趋势15+最大回撤10。"""
    if row.get("defense_data_status") != "OK":
        return 0.0
    ex10 = safe_float(row.get("defense_excess_10d_pct"))
    ex5 = safe_float(row.get("defense_excess_5d_pct"))
    win = safe_float(row.get("defense_down_day_win_rate"))
    avg = safe_float(row.get("defense_down_day_avg_excess_pct"))
    rs5 = safe_float(row.get("defense_rs_change_5d_pct"))
    dd = safe_float(row.get("defense_mdd_advantage_pct"))
    points = (
        35.0 * _clip01(ex10 / DEFENSE_SCORE_CAP_EXCESS_10D) +
        20.0 * _clip01(ex5 / DEFENSE_SCORE_CAP_EXCESS_5D) +
        12.0 * _clip01(win) +
        8.0 * _clip01(avg / DEFENSE_SCORE_CAP_DOWN_AVG) +
        15.0 * _clip01(rs5 / DEFENSE_SCORE_CAP_RS_CHANGE) +
        10.0 * _clip01(dd / DEFENSE_SCORE_CAP_DD_ADVANTAGE)
    )
    return round(points, 2)
