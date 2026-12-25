"""Date-bound stock pool recovery for Cell 2. Candidate lists never replace bar checks."""
import gzip
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from urllib.request import Request, urlopen

import pandas as pd

from .backup import DAILY, NETWORK
from .data import MAIN, EmptyData, IncompletePool, require, universe

UNAVAILABLE = NETWORK + (EmptyData, IncompletePool)
QUOTE_ERRORS = (OSError, UnicodeError, HTTPException, IncompletePool)
RISK = re.compile(r"ST|退", re.I)


def _board(frame):
    part = frame.loc[frame.code.astype(str).str.fullmatch(MAIN)].drop_duplicates()
    if part.code.duplicated().any():
        raise ValueError("同一主板代码存在冲突记录")
    return part.set_index("code")


def _check_size(codes):
    # Independent fallback needs both exchanges, even if one entire response is lost.
    sh = sum(code.startswith("sh.") for code in codes)
    sz = len(codes)-sh
    if len(codes) < 2800 or min(sh,sz) < 1000:
        raise IncompletePool(f"主板覆盖不足，沪 {sh}，深 {sz}")


def _save_pair(path, day, snapshot, basic):
    payload = dict(day=day, snapshot=snapshot.fillna("").to_dict("list"),
                   basic=basic.fillna("").to_dict("list"))
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
            tmp.write(gzip.compress(json.dumps(payload, ensure_ascii=False).encode()))
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _checked_pair(snapshot, basic, day):
    pool, audit = universe(snapshot,basic,pd.Timestamp(day))
    # The same provider may truncate both responses at almost the same code.
    codes = set(pool) | {code for code,_,_ in audit}
    sh = sum(code.startswith("sh.") for code in codes)
    if min(sh,len(codes)-sh) < 1000:
        raise IncompletePool("沪深两市主板清单中至少一市不足 1000 只")
    return pool, audit


def _cached_pair(path, day):
    with gzip.open(path, "rt", encoding="utf-8") as reader:
        pair = json.load(reader)
    if pair["day"] != day:
        raise ValueError("缓存目标日不符")
    return _checked_pair(pd.DataFrame(pair["snapshot"]), pd.DataFrame(pair["basic"]), day)


def _quotes(symbols):
    request = Request("https://hq.sinajs.cn/list="+",".join(symbols),
                      headers={"Referer":"https://finance.sina.com.cn/", "User-Agent":"Mozilla/5.0"})
    with urlopen(request, timeout=12) as response:
        text = response.read().decode("gb18030")
    rows = re.findall(r'hq_str_((?:sh|sz)\d{6})\s*=\s*"([^"]*)"\s*;', text)
    # The endpoint returns empty strings for unused codes. Do not silently drop a batch.
    if len(rows) != len(symbols) or set(dict(rows)) != set(symbols):
        raise IncompletePool(f"新浪批次不完整 {symbols[0]}–{symbols[-1]} · {len(rows)}/{len(symbols)}")
    return rows


def _closed_quote(raw, day):
    fields = raw.split(",")
    if len(fields) < 32 or fields[30] != day or not re.fullmatch(r"(?:1[5-9]|2[0-3]):[0-5]\d:[0-5]\d", fields[31]):
        return None
    try:
        values = [float(fields[i]) for i in (3,8,9)]
    except ValueError:
        return None
    if not all(math.isfinite(v) and v > 0 for v in values):
        return None
    return fields[0].strip()


def sina_names(day):
    # Same code bands as the original seven-table scanner. Keep only T's post-close records.
    symbols = [f"{p}{i:03d}" for p in ("sh600","sh601","sh603","sh605","sz000","sz001",
                                       "sz002","sz003","sz004") for i in range(1000)]
    names = {}
    for start in range(0,len(symbols),300):
        batch = symbols[start:start+300]
        for attempt in range(2):
            try:
                records = _quotes(batch)
                break
            except QUOTE_ERRORS:
                if attempt:
                    raise
                time.sleep(1)
        for symbol,raw in records:
            name = _closed_quote(raw,day)
            if name:
                names[symbol[:2]+"."+symbol[2:]] = name
        if start == 0 and not names:
            raise IncompletePool(f"新浪首批无 {day} 盘后有效报价，不能使用其他日期名单")
        time.sleep(.1)
    _check_size(names)
    return names


def _reference(snapshot, basic, day):
    """Use partial primary results only as evidence, never assume a missing field is safe."""
    names, veto, expected = {}, {}, set()
    if basic is not None:
        require(basic, ["code","type","ipoDate","outDate","status"], "上市资料")
        info = _board(basic)
        ipo = pd.to_datetime(info.ipoDate, format="%Y-%m-%d", errors="coerce")
        end = pd.to_datetime(info.outDate, format="%Y-%m-%d", errors="coerce")
        active = info.type.eq("1") & ipo.le(day) & (end.gt(day) |
                 (info.outDate.fillna("").str.strip().eq("") & info.status.eq("1")))
        veto.update(dict.fromkeys(info.index[~active],"上市区间或类型不符"))
        expected.update(info.index[active])
        if "code_name" in info:
            names.update(info.loc[active,"code_name"].fillna("").str.strip().to_dict())
    if snapshot is not None:
        require(snapshot, ["code","tradeStatus","code_name"], "目标日名单")
        for code,r in _board(snapshot).iterrows():
            name = str(r.code_name).strip()
            names[code] = name
            if r.tradeStatus != "1" or not name or RISK.search(name):
                veto[code] = "目标日交易状态、名称或风险标识异常"
    return names, veto, expected


def _recover(feed, snapshot, basic):
    names, veto, expected = _reference(snapshot, basic, pd.Timestamp(feed.day))
    primary_codes = set(names) | expected
    daily_codes = set()
    try:
        daily = feed.get(DAILY, date=feed.day)
        require(daily, ["code","date","adjustflag","isST","tradestatus"], "日截面")
        board = _board(daily)
        if not board.date.eq(feed.day).all() or not board.adjustflag.eq("3").all():
            raise ValueError("备用核对截面日期或复权不符")
        daily_codes = set(board.index)
        blocked = board[~board.isST.eq("0") | ~board.tradestatus.eq("1")]
        veto.update(dict.fromkeys(blocked.index,"日截面风险警示、停牌或状态缺失"))
    except UNAVAILABLE as exc:
        feed.warn(f"⚠ 无完整目标日截面，须逐股核查交易状态 · {exc}")

    # When both lists are short, the dated industry table may still provide
    # missing display names. It may never add a code or decide eligibility.
    if len(daily_codes) >= 2800 and len(daily_codes - names.keys()) > .02*len(daily_codes):
        try:
            ind = feed.get("query_stock_industry", date=feed.day)
            require(ind, ["code","code_name","updatedate"], "行业名称")
            t = pd.Timestamp(feed.day)
            dates = pd.to_datetime(ind.updatedate, errors="coerce")
            fresh = ind.loc[dates.between(t-pd.Timedelta(days=14),t),["code","code_name"]]
            for code,name in _board(fresh).code_name.dropna().items():
                if code in daily_codes:
                    names.setdefault(code,str(name).strip())
        except NETWORK + (ValueError,) as exc:
            feed.warn(f"⚠ 行业表未补全名称 · {exc}")
    # With a truncated daily snapshot the dated quote scan can still supply candidates.
    source = "baostock_daily"
    codes = daily_codes
    try:
        _check_size(codes)
        if len(codes - names.keys()) > .02*len(codes) or len(primary_codes-codes) > .02*len(primary_codes):
            raise IncompletePool("日截面与名称或上市资料覆盖不足")
    except IncompletePool as exc:
        feed.warn(f"⚠ {exc}，改用新浪分批查询 {feed.day} 主板收盘名单")
        names = sina_names(feed.day)
        source = "sina"
        codes = set(names)
        comparable = (daily_codes | primary_codes) - veto.keys()
        if len(comparable-codes) > .02*len(comparable):
            raise IncompletePool("新浪名单缺少超过 2% 的已知在市、可交易代码")

    pool, audit = {}, []
    for code in sorted(codes | primary_codes | daily_codes):
        name = names.get(code,"")
        if code in veto:
            reason = veto[code]
        elif code not in codes or not name or name.upper() in {"NULL","NAN","NONE"}:
            reason = "目标日清单缺失"
        elif RISK.search(name):
            reason = "风险警示或退市"
        else:
            pool[code] = name
            continue
        audit.append((code,name,reason))
    _check_size(pool)
    feed.pool_source = source
    feed.warn(f"⚠ 备用名单 {source} · {feed.day} 初筛 {len(pool)} 只。上市资料未完整双重核对，"
              "仅在通过目标日及连续日线校验的样本内排名。")
    return pool,audit


def resolve(feed):
    path = feed.context/"verified-pool-v2.json.gz"
    snapshot = basic = None
    for attempt in (1,2):
        try:
            snapshot = feed.get("query_all_stock", day=feed.day)
            basic = feed.get("query_stock_basic")
            result = _checked_pair(snapshot,basic,feed.day)
        except UNAVAILABLE as exc:
            feed.warn(f"⚠ 主板清单第 {attempt} 轮未通过 · {exc}")
            if attempt == 2 or feed.offline:
                break
            print("重新登录并整批重取名单及上市资料",flush=True)
            try:
                feed.login()
            except NETWORK:
                break
        else:
            try:
                _save_pair(path,feed.day,snapshot,basic)
            except OSError as exc:
                feed.warn(f"⚠ 名单缓存写入失败，继续使用本轮已核验的名单 · {exc}")
            feed.pool_source = "baostock"
            return result
    if not feed.refresh and path.is_file():
        try:
            result = _cached_pair(path,feed.day)
        except (ValueError,OSError,EOFError,KeyError,TypeError) as exc:
            feed.warn(f"⚠ 同日缓存复核失败 · {exc}")
        else:
            feed.pool_source = "baostock_cache"
            feed.warn(f"⚠ 已重新核验 {feed.day} 同日完整名单缓存")
            return result
    try:
        return _recover(feed,snapshot,basic)
    except NETWORK + (HTTPException, ValueError) as exc:
        raise RuntimeError(f"{feed.day} 名单重取及备用核验均未通过 · {exc}。"
                           "未发布残缺榜单，请稍后重跑或显式指定其他交易日。") from exc
