"""Cell 2 failover. Never splice bars, infer a risk flag or substitute another date."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .data import Feed as Primary, EmptyData, require, validate

DAILY = "query_daily_history_k_AStock"
NETWORK = (OSError, RuntimeError, IndexError, EOFError, UnicodeError)


def eastmoney(code, days, index=False):
    market, number = code.split(".")
    market_id = {"sh":"1", "sz":"0"}[market]
    params = dict(secid=market_id+"."+number, klt=101, fqt=0 if index else 1,
                  fields1="f1,f2,f3,f4,f5,f6", fields2="f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                  beg=days[0].strftime("%Y%m%d"), end=days[-1].strftime("%Y%m%d"), lmt=len(days))
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get?"+urlencode(params)
    req = Request(url, headers={"Referer":"https://quote.eastmoney.com/", "Accept":"application/json"})
    with urlopen(req, timeout=12) as response:
        payload = json.load(response)
    data = payload.get("data") or {}
    if (payload.get("rc") != 0 or data.get("code") != number or str(data.get("market")) != market_id
            or not data.get("klines")):
        raise ValueError("东方财富返回空行情或市场、代码不匹配")
    columns = "date open close high low volume amount amplitude pct change turn".split()
    rows = [line.split(",") for line in data["klines"]]
    if any(len(r) != len(columns) for r in rows):
        raise ValueError("东方财富日线字段数不符")
    frame = pd.DataFrame(rows, columns=columns)
    frame["code"] = code
    if index:
        return frame[["date","code","close"]]
    frame.attrs["fqt"] = params["fqt"]
    frame["volume"] = pd.to_numeric(frame.volume)*100  # 手 → 股
    return frame


def verify_backup(frame, code, days, daily):
    # Eastmoney does not return a historical ST flag. Use the independent T snapshot.
    require(daily, "date code isST tradestatus adjustflag volume amount".split(), "备用核对截面")
    ref = daily[daily.code.eq(code)].drop_duplicates()
    if len(ref) != 1 or ref.iloc[0].date != str(days[-1].date()) or ref.iloc[0].adjustflag != "3":
        raise ValueError("缺唯一的目标日不复权截面")
    r = ref.iloc[0]
    if r.isST != "0" or r.tradestatus != "1":
        raise ValueError("目标日风险或交易状态未通过")
    # The request explicitly uses fqt=1. Positive volume and amount are checked
    # on every returned bar. Missing sessions are never filled or interpolated.
    last = frame.loc[frame.date.eq(r.date)]
    if len(last) != 1 or float(r.volume) <= 0 or float(r.amount) <= 0:
        raise ValueError("备用行情目标日量额缺失或日期冲突")
    last = last.iloc[0]
    if not (np.isclose(float(last.volume), float(r.volume), atol=100, rtol=.001)
            and np.isclose(float(last.amount), float(r.amount), atol=10, rtol=.001)):
        raise ValueError("备用行情末日成交量或金额与截面冲突")
    raw = frame.copy()
    raw.attrs.update(provider="eastmoney", verified_day=r.date)
    validate(raw, code, days)
    return raw


def save_frame(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        frame.to_csv(temp, index=False, compression="gzip")
    Path(temp.name).replace(path)


class Feed(Primary):
    """Use a same-cutoff snapshot if the SDK is offline. Only for a full scan."""
    def __init__(self, sdk, cache, refresh=False):
        super().__init__(sdk)
        self.root = Path(cache)/"context-v1"
        self.refresh = refresh
        self.offline = False
        self.notes = []
        self.daily = None
        self.context = None
        self.day = None
        self.failed = 0
        self.skip = 0

    def warn(self, message):
        self.notes.append(message)
        print(message, flush=True)

    def login(self):
        try:
            super().login()
            self.offline = False
        except NETWORK as exc:
            if self.refresh:
                raise
            self.offline = True
            self.warn(f"⚠ BaoStock 登录失败，尝试本次截止日缓存 · {exc}")

    def logout(self):
        if not self.offline:
            super().logout()

    def sessions(self, end):
        self.context = self.root/end
        self.notes = self.notes if self.day is None else []
        self.daily = None
        days = super().sessions(end)
        self.day = str(days[-1].date())
        self.context = self.context/self.day
        return days

    def get(self, func, *args, **kwargs):
        # The two universe responses are cached as one validated pair by stock_pool.
        meta = func in ("query_trade_dates", DAILY)
        if func in (DAILY,"query_all_stock") and kwargs.get("day",kwargs.get("date")) != self.day:
            raise ValueError("请求日期与本轮目标日不一致")
        if meta:
            path = self.context/(func+".csv.gz")
        if func == DAILY and self.daily is not None:
            return self.daily
        try:
            if self.offline:
                raise ConnectionError("BaoStock 离线")
            frame = super().get(func, *args, **kwargs)
        except NETWORK:
            if not meta or self.refresh:
                raise
            if not path.is_file():
                raise ConnectionError(f"{func} 失败，缺少同截止日的 {path.name}，不能用其他日期替代")
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
            self.warn(f"⚠ 使用同截止日缓存核验 {func} · {self.context.name}")
        else:
            if meta:
                save_frame(frame, path)
        if func == DAILY:
            self.daily = frame
        return frame

    def stock_pool(self):
        from .market import resolve
        return resolve(self)

    def prepare(self, day):
        # Take the daily status snapshot before a potential mid-run outage.
        try:
            self.get(DAILY, date=day)
        except Exception as exc:
            self.warn(f"⚠ 暂缺备用核对截面，仍先取主源日线 · {exc}")

    def history(self, code, days, index=False):
        if self.day != str(days[-1].date()):
            raise ValueError("日线与本轮目标日不一致")
        cached_index = self.context/(code+".index.csv.gz") if index else None
        skipping = bool(self.skip)
        try:
            if skipping:
                self.skip -= 1
                raise ConnectionError("主源连续失败，短暂跳过")
            frame = super().history(code, days, index)
            self.failed = 0
            if index:
                validate(frame, code, days, index=True)
                save_frame(frame, cached_index)
            return frame
        except NETWORK as exc:
            if index and not self.refresh and cached_index.is_file():
                try:
                    frame = pd.read_csv(cached_index, dtype=str)
                    validate(frame, code, days, index=True)
                except (ValueError, OSError, EOFError):
                    pass
                else:
                    self.warn(f"⚠ {code} 使用同日指数缓存")
                    return frame
            if not skipping and not self.offline:
                self.failed += 1
                if self.failed >= 3:
                    self.skip, self.failed = 20, 0
            reason = str(exc)
        except EmptyData as exc:
            reason = str(exc)
        # A returned primary frame is validated by the caller. Never override
        # a suspension, risk flag, listing history or a conflicting primary bar.
        try:
            daily = None if index else self.get(DAILY, date=str(days[-1].date()))
            frame = eastmoney(code, days, index)
            if not index:
                frame = verify_backup(frame, code, days, daily)
            else:
                validate(frame, code, days, index=True)
                frame.attrs["provider"] = "eastmoney"
        except Exception as error:
            self.skip = 0  # give the primary another chance if both sources fail
            raise RuntimeError(f"主源 {reason} · 备用未通过 {error}") from error
        if index or not any("改用东方财富" in n for n in self.notes):
            self.warn(f"⚠ {code} 改用东方财富整段日线 · {reason}")
        return frame
