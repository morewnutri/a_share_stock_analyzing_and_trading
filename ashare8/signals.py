"""Independent close-of-day screens for tables 9–12. All inputs are validated daily bars."""
from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Giant:
    body_pct: float = 5.0
    volume_multiple: float = 1.5
    resistance_days: int = 20

    def __post_init__(self):
        if not isfinite(self.body_pct) or self.body_pct <= 0:
            raise ValueError("巨阳实体百分比须为正数")
        if not isfinite(self.volume_multiple) or self.volume_multiple <= 1:
            raise ValueError("巨阳放量倍数须大于 1")
        if type(self.resistance_days) is not int or not 1 <= self.resistance_days <= 119:
            raise ValueError("压力位回看须为 1～119 个交易日，保证 120 日日线也能计算")


DEFAULT = Giant()
NAMES = ("巨阳战法", "短期超跌反弹", "短期强势反弹", "中期趋势回调")
FLAGS = ("giant", "oversold", "strong_rebound", "trend_pullback")
FIELDS = (
    "body_pct volume_multiple resistance breakout_pct prev_rsi6 prev_rsi12 rsi6 rsi12",
    "xc_start xc_bias12 xc_red_days xc_height bias12",
    "xc_start xc_height ma20 ma20_before ma20_change",
    "xc_start xc_height ma60 ma60_before ma60_change ma20 atr14 atr_distance",
)
LABELS = dict(body_pct="阳线实体%", volume_multiple="量/前5均量", resistance="前高",
              breakout_pct="突破幅度%", prev_rsi6="昨RSI6", prev_rsi12="昨RSI12",
              rsi6="RSI6", rsi12="RSI12", xc_start="首红日", xc_bias12="首红BIAS12%",
              xc_red_days="连续红柱数", xc_height="当日柱高", bias12="当日BIAS12%",
              ma20_before="5日前MA20", ma20_change="MA20变化%", ma60="MA60",
              ma60_before="5日前MA60", ma60_change="MA60变化%", atr14="ATR14",
              atr_distance="低于MA20的ATR倍数")
SORT = (["-volume_multiple", "-body_pct", "-breakout_pct"], ["xc_bias12"],
        ["-ma20_change"], ["-atr_distance", "-ma60_change"])


def methods(giant=DEFAULT):
    return (
        f"同日满足以下三项。① 阳线实体 (收盘/开盘−1)×100 ≥ {giant.body_pct:g}%，成交量 ≥ 此前5日均量的"
        f" {giant.volume_multiple:g} 倍。② 收盘严格突破此前 {giant.resistance_days} 日最高价。"
        "③ 昨日 RSI6 ≤ RSI12，今日 RSI6 > RSI12。按放量倍数、实体、突破幅度降序。",
        "观察周期 3～5 个交易日。连续吸筹红柱的第一天 BIAS12 ≤ −5%，今天由红转绿。按首红日 BIAS12 升序。",
        "观察周期 5～10 个交易日。今天吸筹首红，MA20 高于5个交易日前。按 MA20 五日变化率降序。",
        "观察周期 20～60 个交易日。今天吸筹首红，MA60 高于5个交易日前，MA20 − 收盘 ≥ 2 × ATR14。"
        "ATR14 取真实波幅的14日简单均值。按偏离倍数、MA60 五日变化率降序。",
    )


NOTE = ("表10–12用33日低点吸筹复现公式，柱高比昨日上升为红、下降为绿。首红指昨日非红、今日红。"
        "观察周期从信号确认后的下一交易日起算，仅跟踪，不是持有要求。")


def _sma(s, n):
    return s.ewm(alpha=1/n, adjust=False).mean()


def _rsi(delta, n):
    denom = _sma(delta.abs(), n)
    return 100 * _sma(delta.clip(lower=0), n) / denom.where(denom > 0)


def accumulation(d):
    """Reproduce the 33-session low signal. Initial undefined ratios contribute zero."""
    avg = (d.open + d.high + d.low + d.close) / 4
    delta = d.low - avg.shift()
    pos = _sma(delta.clip(lower=0), 10)
    ratio = _sma(delta.abs(), 13) / pos.where(pos > 0)
    smooth = ratio.ewm(span=10, adjust=False).mean()
    at_low = d.low.eq(d.low.rolling(33).min())
    impulse = smooth.where(at_low, 0.).fillna(0.)
    return impulse.ewm(span=3, adjust=False).mean()


def describe(d, giant=DEFAULT):
    c = d.close
    close = c.iloc[-1]
    body = (close / d.open.iloc[-1] - 1) * 100
    volume = d.volume.iloc[-1] / d.volume.iloc[-6:-1].mean()
    resistance = d.high.iloc[-giant.resistance_days-1:-1].max()
    r6, r12 = (_rsi(c.diff(), n) for n in (6, 12))
    # Suppress floating point noise when both RSI values coincide (e.g. a monotonic rise).
    spread = (r6 - r12).round(10)
    cross = spread.iloc[-2] <= 0 and spread.iloc[-1] > 0

    height = accumulation(d)
    change = height.diff()
    red = change.gt(0).to_numpy()
    first_red = red[-1] and not red[-2]
    first_green = change.iloc[-1] < 0 and red[-2]
    # Locate the start of exactly the current red run (yesterday's on first green).
    stop = len(d) if red[-1] else len(d)-1
    length = int(np.cumprod(red[:stop][::-1]).sum()) if red[-1] or first_green else 0
    start = stop - length
    bias = 100 * (c / c.rolling(12).mean() - 1)
    initial = bias.iloc[start] if length else np.nan
    ma20, ma60 = (c.rolling(n).mean() for n in (20, 60))
    tr = pd.concat([d.high-d.low, (d.high-c.shift()).abs(), (d.low-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.tail(14).mean()
    distance = (ma20.iloc[-1]-close)/atr if atr > 0 else np.nan
    row = dict(body_pct=body, volume_multiple=volume, resistance=resistance,
               breakout_pct=100*(close/resistance-1), prev_rsi6=r6.iloc[-2], prev_rsi12=r12.iloc[-2],
               rsi6=r6.iloc[-1], rsi12=r12.iloc[-1], rsi_cross=int(cross),
               xc_start=d.date.iloc[start].date().isoformat() if length else "",
               xc_red_days=length, xc_bias12=initial, bias12=bias.iloc[-1],
               xc_height=height.iloc[-1], xc_first_red=int(first_red), xc_first_green=int(first_green),
               ma20_before=ma20.iloc[-6], ma60_before=ma60.iloc[-6], ma60=ma60.iloc[-1],
               ma20_change=100*(ma20.iloc[-1]/ma20.iloc[-6]-1),
               ma60_change=100*(ma60.iloc[-1]/ma60.iloc[-6]-1), atr14=atr, atr_distance=distance)

    def check(key, *conditions):
        failed = [reason for ok, reason in conditions if not ok]
        row["is_"+key] = int(not failed)
        row["fail_"+key+"_reason"] = "|".join(failed)

    check("giant", (body >= giant.body_pct-1e-9, "阳线实体不足"),
          (volume >= giant.volume_multiple, "未放量"), (close > resistance, "未突破前高"),
          (cross, "RSI6未上穿RSI12"))
    check("oversold", (first_green, "非首绿"), (initial <= -5+1e-9, "缺首红或首红BIAS12未达标"))
    check("strong_rebound", (first_red, "非首红"),
          (ma20.iloc[-1] > ma20.iloc[-6]+1e-9, "MA20未上行"))
    check("trend_pullback", (first_red, "非首红"),
          (ma60.iloc[-1] > ma60.iloc[-6]+1e-9, "MA60未上行"),
          (distance >= 2-1e-9, "偏离不足2倍ATR"))
    return row
