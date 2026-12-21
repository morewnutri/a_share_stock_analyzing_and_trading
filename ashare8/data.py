"""Validated, date-scoped BaoStock snapshots. The SDK has process-global state."""
from contextlib import contextmanager
from datetime import datetime, time, timedelta
from pathlib import Path
import re
import signal
import time as clock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .models import MIN_HISTORY_BARS

SHANGHAI = ZoneInfo("Asia/Shanghai")
MAIN = r"(?:sh\.60[0135]|sz\.00[01234])\d{3}"
FIELDS = "date,code,open,high,low,close,volume,amount,adjustflag,turn,tradestatus,pctChg,isST"


def cutoff(now=None, as_of=None):
    now = (now or datetime.now(SHANGHAI)).astimezone(SHANGHAI)
    # Operational buffer, not a promise of data availability.
    limit = now.date() - timedelta(days=int(now.time() < time(18, 15)))
    target = pd.Timestamp(as_of).date() if as_of else limit
    if target > limit:
        raise ValueError("不能使用尚未到收盘数据检查时点的日期")
    return target.isoformat()


@contextmanager
def timeout():
    # Colab runs this in a separate Linux process. Also bound a stuck SDK recv loop.
    def alarm(*args):
        raise TimeoutError("BaoStock 请求超时")
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.alarm(50)
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


class Feed:
    def __init__(self, sdk):
        self.bs = sdk

    def login(self):
        with timeout():
            result = self.bs.login()
            if result.error_code != "0":
                raise ConnectionError(result.error_msg)

    def logout(self):
        try:
            with timeout():
                self.bs.logout()
        except Exception as error:
            print("注销异常", error)

    def get(self, func, *args, **kwargs):
        for attempt in range(2):
            try:
                with timeout():
                    result = getattr(self.bs, func)(*args, **kwargs)
                    records = []
                    while result.error_code == "0" and result.next():
                        records.append(result.get_row_data())
                    if result.error_code != "0":
                        raise ConnectionError(result.error_msg)
                    if func == "query_all_stock" and pd.Timestamp(result.day) != pd.Timestamp(kwargs["day"]):
                        raise ValueError("证券清单日期不一致")
                    if not records:
                        raise ValueError(f"{func} 数据为空")
                    df = pd.DataFrame(records, columns=result.fields)
                    fields = ["code_name","calendar_date","is_trading_day","ipoDate","outDate","isST"]
                    fields.append("tradeStatus" if func=="query_all_stock" else "tradestatus")
                    known = {field.lower():field for field in fields}
                    return df.rename(columns=lambda x: known.get(x.lower(), x.lower()))
            except Exception:
                if attempt:
                    raise
                clock.sleep(1)
                self.login()

    def sessions(self, end):
        start = (pd.Timestamp(end)-pd.Timedelta(days=430)).date().isoformat()
        data = self.get("query_trade_dates", start_date=start, end_date=end)
        dates = pd.DatetimeIndex(data.calendar_date)
        status = data.is_trading_day.astype(str)
        if not dates.equals(pd.date_range(start, end)) or not status.isin(["0","1"]).all():
            raise ValueError("交易日历不完整，停止扫描")
        days = dates[status.eq("1")][-240:]
        if len(days) < MIN_HISTORY_BARS or (pd.Timestamp(end)-days[-1]).days > 15:
            raise ValueError("无可信的最近交易日")
        return days

    def history(self, code, days, index=False):
        return self.get("query_history_k_data_plus", code,
                        "date,code,close" if index else FIELDS,
                        start_date=days[0].date().isoformat(), end_date=days[-1].date().isoformat(),
                        frequency="d", adjustflag="3" if index else "2")


def universe(snapshot, basic, day):
    if snapshot.code.duplicated().any() or basic.code.duplicated().any():
        raise ValueError("证券清单或上市资料代码重复")
    active = snapshot[snapshot.code.str.fullmatch(MAIN)].copy()
    info = basic[basic.code.str.fullmatch(MAIN) & basic.type.eq("1")].copy()
    # Do not use today's status or today's name to prune historical lists.
    info["ipo"] = pd.to_datetime(info.ipoDate, errors="coerce")
    info["out"] = pd.to_datetime(info.outDate, errors="coerce")
    expected = info[info.ipo.le(day) & (info.out.isna() | info.out.gt(day))]
    missing = sorted(set(expected.code)-set(active.code))
    if len(expected) < 2000 or len(active) < 2000 or len(missing) > .02*len(expected):
        raise ValueError("主板清单疑似截断或缺失超过2%，停止排名")
    merged = active.merge(info[["code","ipo","out","outDate","status"]], how="left", on="code")
    pool = {}
    audit = [(c, "", "目标日清单缺失") for c in missing]
    for r in merged.itertuples(index=False):
        name = str(r.code_name).strip()
        if pd.isna(r.ipo) or r.ipo > day or (pd.notna(r.out) and r.out <= day):
            why = "上市区间或类型不符"
        elif pd.isna(r.out) and ((pd.notna(r.outDate) and str(r.outDate).strip()) or r.status != "1"):
            why = "退市状态待查"
        elif r.tradeStatus != "1":
            why = "停牌或交易状态待查"
        elif not name or pd.isna(r.code_name) or re.search(r"ST|退", name, re.I):
            why = "风险警示、退市或名称异常"
        else:
            pool[r.code] = name
            continue
        audit.append((r.code, name, why))
    return pool, audit


def validate(frame, code, days, index=False):
    if frame.empty or not frame.code.eq(code).all():
        raise ValueError("空行情或证券代码不匹配")
    d = frame.copy()
    d["date"] = pd.to_datetime(d.date)
    d = d.drop_duplicates().sort_values("date").reset_index(drop=True)
    if d.date.duplicated().any() or not d.date.isin(days).all():
        raise ValueError("日期冲突或不在目标日历")
    if d.date.iloc[-1] != days[-1]:
        raise ValueError("末日不符")
    if len(d) < MIN_HISTORY_BARS:
        raise ValueError("历史不足120日")
    if not pd.DatetimeIndex(d.date).equals(days[-len(d):]):
        raise ValueError("交易日期缺口")
    if index:
        d["close"] = pd.to_numeric(d.close)
        if not (np.isfinite(d.close) & d.close.gt(0)).all():
            raise ValueError("指数价格无效")
        return d[["date","close"]]
    if not d.adjustflag.eq("2").all():
        raise ValueError("未验证前复权")
    if d.isST.iloc[-1] != "0" or d.tradestatus.iloc[-1] != "1":
        raise ValueError("ST、停牌或状态不明")
    if not d.tradestatus.isin(["0","1"]).all() or not d.tradestatus.tail(120).eq("1").all():
        raise ValueError("近120日有停牌或状态缺失")
    d = d[d.tradestatus.eq("1")].copy().reset_index(drop=True)
    prices = ["open","high","low","close","volume","amount"]
    x = d[prices].apply(pd.to_numeric, errors="coerce")
    if not (np.isfinite(x) & x.gt(0)).all().all():
        raise ValueError("价格、量或金额无效")
    if (x.high < x[["open","close","low"]].max(axis=1)).any() or (x.low > x[["open","close"]].min(axis=1)).any():
        raise ValueError("OHLC不一致")
    d[prices] = x
    turn = pd.to_numeric(d.turn, errors="coerce")
    d["turnover"] = turn.where(np.isfinite(turn) & turn.gt(0))
    d["pct_chg"] = d.close.pct_change(fill_method=None)*100
    return d


def cached(feed, root, code, days, refresh=False):
    if not re.fullmatch(MAIN, code):
        raise ValueError("主板代码无效")
    path = Path(root)/"qfq-v1"/days[-1].date().isoformat()/(code+".csv.gz")
    if path.exists() and not refresh:
        try:
            return validate(pd.read_csv(path, dtype=str, keep_default_na=False), code, days)
        except (ValueError, KeyError, OSError, EOFError, pd.errors.ParserError):
            pass
    raw = feed.history(code, days)
    clean = validate(raw, code, days)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    raw.to_csv(temp, index=False, compression="gzip")
    temp.replace(path)
    return clean
