"""Inspect one stock day by day. This does not produce a cross-sectional rank."""
import argparse
import re
import pandas as pd

from .data import MAIN, Feed, cutoff, validate
from .models import compute_indicators
from .screen import alignment


def trace(feed, code, month):
    if not re.fullmatch(MAIN,code) or not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError("参数示例 sz.002832 2026-03")
    period = pd.Period(month, freq="M")
    end = min(period.end_time.date().isoformat(), cutoff())
    days = feed.sessions(end)
    raw = feed.history(code, days)
    data = []
    for i, day in enumerate(days):
        if day.to_period("M") != period:
            continue
        row = {"date":day.date().isoformat()}
        try:
            d = validate(raw.loc[pd.to_datetime(raw.date) <= day], code, days[:i+1])
            out = alignment(compute_indicators(d))
            row.update(out, close=d.close.iloc[-1])
        except ValueError as error:
            row.update(phase=str(error))
        data.append(row)
    if not data:
        raise ValueError("区间没有可用交易日")
    cols = "date close phase strict_today age first_date recent extended bias20 gain20 gain60".split()
    return pd.DataFrame(data).reindex(columns=cols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("code")
    parser.add_argument("month")
    args = parser.parse_args()
    import baostock
    source = Feed(baostock)
    source.login()
    try:
        rows = trace(source, args.code, args.month)
        print("仅检查单股日线与均线条件，未核对逐日证券名单或横向排名")
        print(rows.rename(columns=dict(date="日期",close="前复权收盘",phase="状态",
            strict_today="满足表6均线",age="连续排列日",first_date="排列起点",recent="近3日同升",
            extended="涨幅偏大",bias20="偏离20线%",gain20="20日涨幅%",gain60="60日涨幅%"))
            .round(2).to_string(index=False))
    finally:
        source.logout()
