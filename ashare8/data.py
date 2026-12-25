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
    expired = False
    def alarm(*args):
        nonlocal expired
        expired = True
        raise TimeoutError("BaoStock 请求超时")
    if not hasattr(signal, "SIGALRM"):
        yield lambda: None
        return
    previous = signal.signal(signal.SIGALRM, alarm)
    def progress():
        # Some SDK paths log a socket error and turn it into end-of-data.
        if expired:
            raise TimeoutError("BaoStock 请求超时，丢弃本次不完整响应")
        signal.alarm(50)
    try:
        progress()
        yield progress
        if expired:
            raise TimeoutError("BaoStock 请求超时，丢弃本次不完整响应")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


class EmptyData(ValueError):
    """A successful query returned no rows."""


class IncompletePool(ValueError):
    """The response is nonempty but its market coverage is inadequate."""


class Feed:
    def __init__(self, sdk):
        self.bs = sdk

    def login(self):
        for attempt in range(1,4):
            try:
                with timeout():
                    result = self.bs.login()
                    if result.error_code != "0":
                        raise ConnectionError(f"{result.error_code} {result.error_msg}")
                return
            except (OSError,RuntimeError,IndexError,EOFError,UnicodeError) as exc:
                if attempt == 3:
                    raise ConnectionError(f"BaoStock 登录连续失败，未取得行情。{exc}") from exc
                print(f"BaoStock 登录失败，准备第 {attempt+1} 次连接 · {exc}",flush=True)
                clock.sleep(attempt)


    def logout(self):
        try:
            with timeout():
                self.bs.logout()
        except Exception as error:
            print("注销异常", error)

    def get(self, func, *args, allow_empty=False, **kwargs):
        for attempt in range(2):
            try:
                with timeout() as progress:
                    result = getattr(self.bs, func)(*args, **kwargs)
                    progress()
                    records = []
                    while result.error_code == "0" and result.next():
                        records.append(result.get_row_data())
                        if len(records) % 100 == 0:
                            progress()
                    if result.error_code != "0":
                        raise ConnectionError(f"{func} {result.error_code} {result.error_msg}")
                    if func == "query_all_stock" and pd.Timestamp(result.day) != pd.Timestamp(kwargs["day"]):
                        raise ValueError("证券清单日期不一致")
                    if not records and not allow_empty:
                        raise EmptyData(f"{func} 数据为空")
                    df = pd.DataFrame(records, columns=result.fields)
                    fields = ["code_name","calendar_date","is_trading_day","ipoDate","outDate","isST"]
                    fields.append("tradeStatus" if func=="query_all_stock" else "tradestatus")
                    known = {key.replace("_","").lower():key for key in fields}
                    def normalize(x):
                        col = str(x).strip().lower()
                        return known.get(col.replace("_",""), col)
                    df = df.rename(columns=normalize)
                    if df.columns.duplicated().any():
                        raise ValueError(f"{func} 返回了重复字段")
                    return df
            except Exception as exc:
                if attempt:
                    raise
                print(f"{func} 读取失败，重新登录后重取 · {exc}", flush=True)
                clock.sleep(1)
                self.login()
                if getattr(self, "offline", False):
                    raise ConnectionError("BaoStock 重连失败")

    def sessions(self, end):
        start = (pd.Timestamp(end)-pd.Timedelta(days=430)).date().isoformat()
        data = self.get("query_trade_dates", start_date=start, end_date=end)
        require(data, ["calendar_date","is_trading_day"], "交易日历")
        data = data.drop_duplicates().sort_values("calendar_date")
        dates = pd.DatetimeIndex(pd.to_datetime(data.calendar_date.astype(str)))
        status = data.is_trading_day.astype(str).str.strip()
        if not dates.normalize().strftime("%Y-%m-%d").equals(pd.date_range(start,end).strftime("%Y-%m-%d")) or not status.isin(["0","1"]).all():
            raise ValueError(f"交易日历不完整，要求 {start} 到 {end} 共431个自然日，收到 {len(data)} 行。停止扫描")
        days = dates[status.eq("1")][-240:]
        if len(days) < MIN_HISTORY_BARS or (pd.Timestamp(end)-days[-1]).days > 15:
            raise ValueError("无可信的最近交易日")
        return days

    def history(self, code, days, index=False):
        return self.get("query_history_k_data_plus", code,
                        "date,code,close" if index else FIELDS,
                        start_date=days[0].date().isoformat(), end_date=days[-1].date().isoformat(),
                        frequency="d", adjustflag="3" if index else "2")


def require(frame, names, source):
    missing = sorted(set(names)-set(frame.columns))
    if missing:
        raise ValueError(f"{source}缺少 {missing}，实际字段 {list(frame.columns)}")


def universe(snapshot, basic, day):
    require(snapshot, ["code","code_name","tradeStatus"], "目标日名单")
    require(basic, ["code","type","ipoDate","outDate","status"], "上市资料")
    def scope(df, fields):
        part = df[fields].copy()
        part["code"] = part.code.astype(str).str.strip().str.lower()
        part = part[part.code.str.fullmatch(MAIN)].copy()
        for field in fields[1:]:
            part[field] = part[field].fillna("").astype(str).str.strip()
        return part.drop_duplicates()
    # Identical provider repeats and duplicates outside the stock scope carry
    # no information. Contradictory records within the scope must never win.
    active = scope(snapshot, ["code","tradeStatus","code_name"])
    info = scope(basic, ["code","type","ipoDate","outDate","status"])
    info = info[info.type.eq("1")].copy()
    for title, f in [("交易清单",active),("证券资料",info)]:
        conflict = f.code.duplicated(keep=False)
        if conflict.any():
            raise ValueError(f"{title}主板代码记录冲突 {f.code[conflict].unique()[:5].tolist()}")
    info["ipo"] = pd.to_datetime(info.ipoDate, format="%Y-%m-%d", errors="coerce")
    info["out"] = pd.to_datetime(info.outDate, format="%Y-%m-%d", errors="coerce")
    expected = info[info.ipo.le(day) & (info.out.gt(day) |
                    (info.outDate.eq("") & info.status.eq("1")))]
    missing = sorted(set(expected.code)-set(active.code))
    unknown = sorted(set(active.code)-set(info.code))
    print(f"目标日主板清单 {len(active)} · 预计在市 {len(expected)} · 缺名单 {len(missing)} · 缺资料 {len(unknown)}",flush=True)
    if (len(expected) < 2000 or len(active) < 2000 or len(missing) > .02*len(expected)
            or len(unknown) > .02*len(active)):
        raise IncompletePool(f"主板名单或资料不全，暂停排名。名单缺口示例 {missing[:3]}，基础资料缺口示例 {unknown[:3]}")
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
    secondary = frame.attrs.get("provider") == "eastmoney"
    fields = ["code","date","close"]
    if not index:
        fields += ["open","high","low","volume","amount","turn"]
        if not secondary:
            fields += ["adjustflag","isST","tradestatus"]
    require(frame, fields, code+"日线")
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
        d["close"] = d.close.astype(float)
        if not (np.isfinite(d.close) & d.close.gt(0)).all():
            raise ValueError("指数价格无效")
        return d[["date","close"]]
    if secondary:
        if frame.attrs.get("verified_day") != str(days[-1].date()) or frame.attrs.get("fqt") != 1:
            raise ValueError("备用日线未核对截面或未请求前复权")
    else:
        for key in ("adjustflag","isST","tradestatus"):
            d[key] = d[key].astype(str).str.strip()
        if not d.adjustflag.eq("2").all():
            raise ValueError("未验证前复权")
        if d.isST.iloc[-1] not in ("0","1") or not d.tradestatus.isin(["0","1"]).all():
            raise ValueError("风险标识或交易状态缺失")
        if d.tradestatus.iloc[-1] != "1":
            raise ValueError("交易清单与末日日线状态冲突")
        if d.isST.iloc[-1] == "1":
            raise ValueError("目标日ST")
        if not d.tradestatus.tail(120).eq("1").all():
            raise ValueError("近120日有停牌")
        d = d[d.tradestatus.eq("1")].copy().reset_index(drop=True)
    prices = ["open","high","low","close","volume","amount"]
    # Parse decimal strings with the same round trip as the cached CSV.
    x = d[prices].astype(float)
    if not (np.isfinite(x) & x.gt(0)).all().all():
        raise ValueError("价格、量或金额无效")
    if (x.high < x[["open","close","low"]].max(axis=1)).any() or (x.low > x[["open","close"]].min(axis=1)).any():
        raise ValueError("OHLC不一致")
    d[prices] = x
    try:
        turn = d.turn.astype(float)
    except (ValueError, TypeError):
        turn = pd.to_numeric(d.turn, errors="coerce")
    d["turnover"] = turn.where(np.isfinite(turn) & turn.gt(0) & turn.le(100))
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
    if raw.attrs.get("provider") == "eastmoney":
        clean.attrs.update(raw.attrs)
        return clean  # do not pollute the primary cache
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    raw.to_csv(temp, index=False, compression="gzip")
    temp.replace(path)
    return clean
