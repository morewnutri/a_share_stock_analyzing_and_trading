"""经典模式保留低位异动的涨幅和背离评分，以及抗跌的原权重。"""
import numpy as np
import pandas as pd
from .models import (safe_float, _clip01, score_pre_breakout, score_breakout_start,
                     score_uptrend, score_low_volume_spike as volume_score, LOW_MAX_PRICE_RISE_PCT)

DEFENSE_SCORE_CAP_EXCESS_10D = 12.0     # 35分封顶位置
DEFENSE_SCORE_CAP_EXCESS_5D = 8.0       # 20分封顶位置
DEFENSE_SCORE_CAP_DOWN_AVG = 2.0        # 指数下跌日的日均超额收益达到2个百分点，8分封顶
DEFENSE_SCORE_CAP_RS_CHANGE = 6.0       # 5日相对强弱线涨6%，15分封顶
DEFENSE_SCORE_CAP_DD_ADVANTAGE = 8.0    # 10日最大回撤优势8个百分点，10分封顶



def score_low_volume_spike(row: pd.Series) -> float:
    """量和换手只取较强者，保留温和涨幅及量价背离加分。"""
    score = volume_score(row)
    price_gain = safe_float(row.get("low_price_rise_pct"))
    diverge = safe_float(row.get("low_amplification_price_multiple"))
    if pd.notna(price_gain) and 0 < price_gain <= LOW_MAX_PRICE_RISE_PCT:
        score += 14.0 * (1.0 - price_gain / LOW_MAX_PRICE_RISE_PCT)
    if pd.notna(diverge) and diverge > 0:
        score += min(diverge / 5.0, 12.0)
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
