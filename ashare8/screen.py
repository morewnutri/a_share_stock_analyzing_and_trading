"""Closed bars only. No orders, position sizing or implied returns."""
import numpy as np
import pandas as pd

from . import models as m, classic as original, signals
from .chips import calc_moving_chip_profile, _empty_chip_result

NAMES = ("预启动", "突破启动", "已启动", "低位放量异动", "逆势抗跌",
         "多头排列", "逆势抗跌＋多头排列", "低估修复观察") + signals.NAMES
FLAGS = ("pre_breakout", "breakout_start", "uptrend", "low_volume_spike",
         "relative_defense", "bull_ma", "defense_bull_combo", "value") + signals.FLAGS
# Percentages. Research defaults, not estimated probabilities.
HEAT = {"bias20": 8., "gain20": 15., "gain60": 30.}


def streak(mask):
    bits = np.asarray(mask, dtype=bool)
    return int(np.cumprod(bits[::-1]).sum())


def alignment(d):
    # Age follows the order only. A one-day dip in slopes cannot reset the clock.
    ma = d[["ma5", "ma10", "ma20", "ma30"]].to_numpy()
    ordered = (np.diff(ma, axis=1) < -1e-10).all(axis=1)
    strict = ordered & (np.diff(ma, axis=0, prepend=np.nan) > 1e-10).all(axis=1)
    age = streak(ordered)
    left = age == len(d) - 29
    recent = int(strict[-3:].sum())
    repeat = bool(age and ordered[max(0, len(d)-age-10):len(d)-age].any())
    c = d.close.to_numpy()
    pct = dict(bias20=100*(c[-1]/ma[-1, 2]-1), gain20=100*(c[-1]/c[-21]-1),
               gain60=100*(c[-1]/c[-61]-1))
    heat = max(pct[k]/limit for k, limit in HEAT.items())
    if not strict[-1]:
        phase, tier = "未满足四线同升" if age else "未排列", 5
    elif left:
        phase, tier = "起点早于窗口或未知", 4
    elif age <= 5 and repeat:
        phase, tier = "近期重新排列", 2
    elif age <= 5:
        phase, tier = ("初排·近3日多次同升" if recent >= 2 else "初排·待观察"), 0
    elif age <= 15:
        phase, tier = "延续", 1
    else:
        phase, tier = "成熟", 3
    return dict(**pct, age=age, age_lower_bound=left, repeat=repeat,
                first_date=d.date.iloc[-age].date().isoformat() if age and not left else "",
                strict_days=streak(strict), recent=recent, phase=phase, tier=tier,
                heat=heat, extended=int(heat >= 1), ordered_today=bool(ordered[-1]),
                strict_today=bool(strict[-1]))


def range_metrics(d):
    """Use 60 completed prior sessions, then independently check the latest close."""
    w = d.iloc[-61:-1]
    c = w.close.to_numpy()
    lo, hi = float(w.low.quantile(.10)), float(w.high.quantile(.90))
    span = hi-lo
    if span <= 1e-10:
        return dict(is_range=0, fail_range_reason="无波幅", box_lo=lo, box_hi=hi, box_width=0.,
                    box_type="无波幅", box_pos=np.nan, inside=np.nan, drift=np.nan, slope=np.nan,
                    legs=0, abs_drift=np.nan)
    width = 100*span/lo
    pos = (float(d.close.iloc[-1])-lo)/span
    inside = np.mean((c >= lo) & (c <= hi))
    drift = (np.median(c[-15:])-np.median(c[:15]))/span
    slope = np.polyfit(np.arange(60), c, 1)[0]*59/span
    # A visit must actually reach the opposite band before another leg counts.
    marks = np.where(c <= lo+.25*span, -1, np.where(c >= hi-.25*span, 1, 0))
    edges = marks[marks != 0]
    legs = int(np.count_nonzero(np.diff(edges)))
    checks = {"宽度越界": 4 <= width <= 25, "区间覆盖不足": inside >= .80,
              "中枢漂移": abs(drift) <= .35, "趋势斜率偏大": abs(slope) <= .45,
              "往返不足": legs >= 3, "收盘已离箱": 0 <= pos <= 1}
    return dict(is_range=int(all(checks.values())), box_lo=lo, box_hi=hi, box_width=width,
                box_type="窄箱" if width <= 12 else "宽箱", box_pos=pos*100,
                inside=inside*100, drift=drift*100, slope=slope*100, legs=legs,
                abs_drift=abs(drift), fail_range_reason="|".join(k for k,v in checks.items() if not v))


def describe(hist, code, name, indices, classic=False, chips=True, giant=signals.DEFAULT):
    d = m.compute_indicators(hist)
    if classic:
        d["vma20"] = d.volume.rolling(20).mean()
        d["turnover_ma20"] = d.turnover.rolling(20).mean()
        d["breakout_prev_high_20"] = d.close.ge(d.prev_high_20).astype(int)
    source = "baostock" if pd.notna(d.turnover.iloc[-1]) else "missing"
    row = m.summarize_last_row(d, code, name, "baostock", source)
    row.update(m.compute_bull_ma_metrics(d))
    row.update(alignment(d))
    row.update(signals.describe(d, giant))
    c = d.close.to_numpy()
    row.update(prior20=100*(c[-6]/c[-26]-1), rebound5=100*(c[-1]/c[-6]-1),
               amount20=d.amount.tail(20).mean()/1e8 if "amount" in d else np.nan)
    if classic:
        row["pre_turnover_bonus"] = 12 if row["turnover_ratio_20"] >= 1.5 else 0
        row.update(_empty_chip_result())
        # Only stocks eligible for tables 1–3 can use chip points.
        if chips and (not m._pre_fail_reason(row) or not m._uptrend_fail_reason(row)):
            d["chip_center_source"] = "ohlc4"
            row.update(calc_moving_chip_profile(d, "baostock", source, "forward_adjusted"))
    row.update(m.compute_relative_defense_metrics(d, code, indices))
    days = streak(d.breakout_prev_high_20)
    row.update(break_days=days, first_break=int(days == 1),
               break_gap=100*(row["close"]/row["prev_high_20"]-1),
               cross=int(d.dif.iloc[-1] > d.dea.iloc[-1] and d.dif.iloc[-2] <= d.dea.iloc[-2]),
               price_slope_pct=100*row["close_slope_5"]/row["close"])
    return row


def rank(rows, top=30, classic=False):
    """Rank technical tables only. Valuation needs the entire pool and external data."""
    if top < 1 or not rows:
        raise ValueError("没有可排名的个股或 top 非正")
    df = pd.DataFrame(rows).sort_values("code").reset_index(drop=True)
    if df.code.duplicated().any() or df.date.isna().any() or df.date.nunique() != 1:
        raise ValueError("股票重复或交易日不一致")
    reasons = (m._pre_fail_reason, m._breakout_fail_reason, m._uptrend_fail_reason,
               m._low_spike_fail_reason, m._relative_defense_fail_reason, m._bull_ma_fail_reason)
    scoring = original if classic else m
    scores = [getattr(scoring, "score_"+key) for key in FLAGS[:5]]
    for key, check in zip(FLAGS, reasons):
        df["fail_"+key+"_reason"] = df.apply(check, axis=1)
        df["is_"+key] = df["fail_"+key+"_reason"].eq("").astype(int)
    for key, score in zip(FLAGS, scores):
        df["score_"+key] = df.apply(score, axis=1)
    if not df.is_bull_ma.eq(df.strict_today.astype(int)).all():
        raise AssertionError("多头排列判定与计龄口径不符")
    df["breakout_event"] = df.is_breakout_start.copy()
    for stronger, weaker in (("uptrend", "breakout_start"), ("uptrend", "pre_breakout"),
                             ("breakout_start", "pre_breakout")):
        taken = df["is_"+stronger].eq(1) & df["is_"+weaker].eq(1)
        df.loc[taken, "is_"+weaker] = 0
        df.loc[taken, "fail_"+weaker+"_reason"] = "HIGHER_STAGE_"+stronger.upper()
    df["stage"] = np.select([df["is_"+k].eq(1) for k in FLAGS[:3]], FLAGS[:3], default="none")
    df["is_defense_bull_combo"] = df.is_relative_defense & df.is_bull_ma
    df["legacy_strength"] = df.apply(m.legacy_strength, axis=1)
    df["combo"] = (m.COMBO_DEFENSE_WEIGHT*df.score_relative_defense +
                   m.COMBO_BULL_WEIGHT*df.legacy_strength).round(2)

    def ordered(key, fields):
        cols = [s.lstrip("-") for s in fields] + ["code"]
        asc = [not s.startswith("-") for s in fields] + [True]
        return df.loc[df["is_"+key].eq(1)].sort_values(cols, ascending=asc).index

    old = ordered("bull_ma", ["-legacy_strength", "-bull_ma30_slope5_pct", "-bull_ma20_slope5_pct"])
    df.loc[old, "old_rank"] = np.arange(1, len(old)+1)
    early = ["extended", "tier", "-confirmed"]
    df["confirmed"] = (df.recent >= 2).astype(int)
    keys = [["-score_"+k, "-vol_ratio_20", "-price_slope_pct"] for k in FLAGS[:3]]
    keys += [["-score_low_volume_spike", "-low_volume_ratio_3d"],
             ["-score_relative_defense", "-defense_excess_10d_pct", "-defense_down_day_win_rate"],
             early + ["age", "heat", "-legacy_strength"],
             early + ["-combo", "age", "heat"]]
    if classic:
        keys[:3] = [["-score_"+k, "-vol_ratio_20", "-close_slope_5"] for k in FLAGS[:3]]
        keys[3].append("-low_turnover_ratio_3d")
        keys[4].append("-defense_excess_5d_pct")
        keys[6] = ["-combo", "-score_relative_defense", "-legacy_strength", "-defense_excess_10d_pct"]
    order = [ordered(k, fields) for k, fields in zip(FLAGS, keys)]
    df.loc[order[5], "new_rank"] = np.arange(1, len(order[5])+1)
    if classic:
        order[5] = old
    tables = {name: df.loc[idx[:top]].copy() for name, idx in zip(NAMES[:7], order, strict=True)}
    for name, flag, fields in zip(signals.NAMES, signals.FLAGS, signals.SORT, strict=True):
        tables[name] = df.loc[ordered(flag, fields)[:top]].copy()
    return df, tables
