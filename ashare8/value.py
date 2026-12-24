"""Table 8. Relative multiples, a prior selloff and a separate recovery window."""
import re
import numpy as np
import pandas as pd

from .data import require

TITLE = "低估修复观察"
METHOD = (
    "同行限同一分类标准和行业，剔除自身。金融、地产、采矿、钢铁、有色用 PB，其余用 PE。"
    "两倍数均为正的同行≥10只。折价＝(1−倍数/同行中位数)×100%，要求≥15%，"
    "同行分位≤25%，自身此前最多239日分位≤35%（至少180个正值）。分位按相等计半。"
    "PB/PE 不低于同行中位数的70%。最近可核实报告与上年同期净利润均正且同比不降。"
    "T−25至T−5下跌且落后同行≥3个百分点，最近5日上涨且跑赢同行，站上MA10，"
    "MA20正偏离≤8%，近20日日均成交额≥0.5亿元。按近期超额降序、自身及同行分位升序。"
    "仅作复核线索。高峰利润、资产减值、现金流和公告风险需人工检查。"
)
COLUMNS = ("industry multiple ratio peer_n peer_median discount peer_pct history_pct history_n "
           "pettm pbmrq book_yield profit_yoy stat_date pub_date prior20 lag_pp rebound5 recovery_pp amount20")
LABELS = dict(industry="行业", multiple="口径", ratio="当前倍数", peer_n="同行数", peer_median="同行中位",
              discount="折价%", peer_pct="同行分位%", history_pct="自身分位%", history_n="历史样本",
              pettm="PE(TTM)", pbmrq="PB(MRQ)", book_yield="PB/PE(%)", profit_yoy="净利润同比%",
              stat_date="报告期", pub_date="披露日", prior20="此前20日%", lag_pp="此前超额pp",
              rebound5="近5日%", recovery_pp="近5日超额pp", amount20="日均成交亿")


def basis(industry):
    # CSRC industry code or SW industry name. Never use concept-board membership.
    pb = re.search(r"^(?:J6[6-9]|K70|B(?:0[6-9]|1[01])|C3[12])|银行|非银金融|房地产|煤炭|钢铁|有色金属|采掘|石油石化|采矿", industry)
    return "PB" if pb else "PE"


def percentile(x, ref):
    return 100 * ((ref < x).sum() + .5 * (ref == x).sum()) / len(ref)


def snapshot(feed, df, day):
    t = str(day.date())
    cols = ["code","industry","industryclassification","updatedate"]
    raw = feed.get("query_stock_industry", date=t)
    require(raw, cols, "行业")
    ind = raw[cols].copy()
    for k in cols:
        ind[k] = ind[k].fillna("").astype(str).str.strip()
    ind["updatedate"] = pd.to_datetime(ind.updatedate, errors="coerce")
    ind = ind[ind.updatedate.between(day-pd.Timedelta(days=14),day)
              & ~ind.industry.isin(["","未知","其他","暂无","--","未分类","综合"])
              & ind.industryclassification.ne("")].drop_duplicates()
    # Multiple classifications or conflicting rows for the same stock are ambiguous.
    ind = ind[~ind.code.duplicated(keep=False)].set_index("code")
    raw = feed.get("query_daily_history_k_AStock", date=t)
    cols = "code date pettm pbmrq adjustflag tradestatus isST".split()
    require(raw, cols, "日估值")
    val = raw[cols].drop_duplicates()
    val = val[~val.code.duplicated(keep=False) & val.date.eq(t) & val.adjustflag.eq("3")
              & val.tradestatus.eq("1") & val.isST.eq("0")].set_index("code")
    result = df[["code","prior20","rebound5","amount20","close","ma10","bias20"]].copy()
    result["symbol"] = np.where(df.code.str.startswith("6"),"sh.","sz.") + df.code
    result = result.join(ind,on="symbol").join(val[["pettm","pbmrq"]],on="symbol")
    for col in ("pettm","pbmrq"):
        result[col] = pd.to_numeric(result[col],errors="coerce").replace([np.inf,-np.inf],np.nan)
    result["covered"] = result.symbol.isin(val.index) & result.industry.notna()
    result["positive"] = result.pettm.gt(0) & result.pbmrq.gt(0)
    result["multiple"] = result.industry.fillna("").map(basis).where(result.industry.notna())
    result["ratio"] = result.pbmrq.where(result.multiple.eq("PB"),result.pettm).where(result.positive)
    result["book_yield"] = 100*result.pbmrq.where(result.positive)/result.pettm.where(result.positive)
    return result


def history(feed, row, days):
    raw = feed.get("query_history_k_data_plus",row.symbol,
                   "date,code,adjustflag,tradestatus,peTTM,pbMRQ",
                   start_date=str(days[0].date()),end_date=str(days[-1].date()),
                   frequency="d",adjustflag="3")
    require(raw,"date code adjustflag tradestatus pettm pbmrq".split(),"历史估值")
    raw = raw.drop_duplicates().copy()
    dates = pd.DatetimeIndex(pd.to_datetime(raw.date))
    if (not raw.code.eq(row.symbol).all() or not raw.adjustflag.eq("3").all()
            or dates.has_duplicates or not dates.isin(days).all()
            or not dates.sort_values().equals(days[-len(raw):])
            or not raw.tradestatus.isin(["0","1"]).all()):
        raise ValueError("历史估值日期、代码或复权异常")
    ratio = pd.to_numeric(raw["pbmrq" if row.multiple=="PB" else "pettm"],errors="coerce")
    valid = raw.tradestatus.eq("1") & np.isfinite(ratio) & ratio.gt(0)
    current = ratio[valid & (dates == days[-1])]
    if len(current)!=1 or not np.isclose(current.iloc[0],row.ratio,atol=.0001,rtol=.0001):
        raise ValueError("日截面与历史末日估值不符")
    past = ratio[valid & (dates < days[-1])].to_numpy()
    return len(past), percentile(row.ratio,past) if len(past)>=180 else np.nan


def financials(feed, symbol, day):
    def read(period):
        report = feed.get("query_profit_data",code=symbol,year=period.year,
                          quarter=period.quarter,allow_empty=True)
        if report.empty:
            return None
        require(report,["code","statdate","pubdate","netprofit"],"利润表")
        end = period.end_time.normalize()
        pub = pd.to_datetime(report.pubdate,errors="coerce")
        if (not report.code.eq(symbol).all() or not pd.to_datetime(report.statdate).eq(end).all()
                or pub.isna().any() or pub.le(end).any()):
            raise ValueError("财报代码、报告期或披露日异常")
        # Publication time is unknown. Use only reports published BEFORE the target date.
        known = report.loc[pub.lt(day)].drop_duplicates()
        if known.empty:
            return None
        if len(known)!=1:
            raise ValueError("同一报告期有多条财报")
        profit = float(known.netprofit.iloc[0])
        if not np.isfinite(profit):
            raise ValueError("净利润缺失")
        return profit, str(known.pubdate.iloc[0])

    for offset in (1,2,3):
        period = day.to_period("Q")-offset
        if (day-period.end_time.normalize()).days>180:
            break
        now = read(period)
        if now is None:
            continue
        old = read(period-4)
        if old is None:
            raise ValueError("缺上年同期报告")
        return dict(stat_date=str(period.end_time.date()),pub_date=now[1],prior_pub=old[1],
                    profit=now[0],profit_base=old[0],
                    profit_yoy=100*(now[0]/old[0]-1) if old[0]>0 else np.nan)
    raise ValueError("无180日内可核实报告")


def evaluate(feed, df, days, notes):
    t = days[-1]
    data = snapshot(feed,df,t)
    coverage = data.covered.mean()
    notes.append(f"表8 · {t.date()} 行业及日估值截面可对齐 {data.covered.sum()}/{len(df)}，"
                 f"其中 PE、PB 同为正 {(data.covered & data.positive).sum()}。")
    if coverage < .90:
        raise ValueError(f"行业及日估值截面覆盖 {coverage:.1%} 低于90%")
    data["value_status"] = "缺行业或估值截面"
    for k in "peer_n peer_median discount peer_pct peer_yield lag_pp recovery_pp history_n history_pct profit_yoy profit profit_base".split():
        data[k] = np.nan
    for k in ["stat_date","pub_date","prior_pub"]:
        data[k] = ""
    data["cheap_peer"] = False
    data["price_turn"] = False
    data["is_value"] = 0
    for _, g in data.groupby(["industryclassification","industry"],sort=False):
        complete = g.covered & g.pettm.notna() & g.pbmrq.notna()
        pool = g[complete & g.positive]
        data.loc[g.index,"value_status"] = "行业数据不足"
        if complete.mean()<.8 or len(pool)<11:
            continue
        data.loc[g.index[complete],"value_status"] = "PE或PB非正"
        data.loc[g.index[~complete],"value_status"] = "缺当日估值"
        # Exclude self from BOTH the multiple and return benchmark.
        v = pool.ratio.to_numpy()
        y = pool.book_yield.to_numpy()
        moves = pool[["prior20","rebound5"]].to_numpy()
        for j,(i,r) in enumerate(pool.iterrows()):
            peers = np.delete(v,j)
            med = np.median(peers)
            pct = percentile(r.ratio,peers)
            discount = 100*(1-r.ratio/med)
            typical = np.median(np.delete(y,j))
            lag,lead = moves[j]-np.median(np.delete(moves,j,axis=0),axis=0)
            cheap = discount>=15-1e-9 and pct<=25
            turn = (r.prior20<0 and lag<=-3 and r.rebound5>0 and lead>0
                    and r.close>r.ma10 and r.bias20<=8 and r.amount20>=.5)
            data.loc[i,["peer_n","peer_median","discount","peer_pct","peer_yield","lag_pp","recovery_pp"]] = (
                len(peers),med,discount,pct,typical,lag,lead)
            data.at[i,"cheap_peer"] = cheap
            data.at[i,"price_turn"] = turn
            if not cheap:
                why = "同行折价或分位不足"
            elif r.book_yield<.7*typical:
                why = "相对盈利能力偏低"
            elif not turn:
                why = "未满足先跌后强、乖离或流动性条件"
            else:
                why = "待查历史"
            data.at[i,"value_status"] = why
    targets = data[data.value_status.eq("待查历史")]
    data["pending_review"] = data.index.isin(targets.index)
    print(f"表8 同行折价 {data.cheap_peer.sum()} · 需核对历史及财报 {len(targets)}",flush=True)
    for i,row in targets.iterrows():
        try:
            n,p = history(feed,row,days)
            data.at[i,"history_n"] = n
            data.at[i,"history_pct"] = p
            if n<180:
                why = "历史正值不足180日"
            elif p>35:
                why = "自身历史分位偏高"
            else:
                facts = financials(feed,row.symbol,t)
                for k,x in facts.items():
                    data.at[i,k] = x
                if facts["profit_base"]<=0 or facts["profit"]<=0 or facts["profit_yoy"]<0:
                    why = "利润非正或同比下降"
                else:
                    why = "通过"
                    data.at[i,"is_value"] = 1
        except (ValueError,TypeError,KeyError,OSError,RuntimeError) as exc:
            why = "未核实 · "+str(exc)[:160]
        data.at[i,"value_status"] = why
    notes.append("表8 · 各股首个未通过环节或最终结果（全量见 valuation.csv）　"+
                 "　".join(f"{k} {v}" for k,v in data.value_status.value_counts().head(12).items()))
    return data


def attach(feed, df, days, notes, top):
    try:
        data = evaluate(feed,df,days,notes)
        extra = data.drop(columns=data.columns.intersection(df.columns))
        unresolved = data.value_status.str.startswith(("未核实","历史正值不足"))
        missing = data.value_status.str.startswith(("缺","行业数据不足"))
        # Keep unknown per-stock results distinct from a verified rejection in the exports.
        extra["is_value"] = extra.is_value.astype("Int64").mask(missing | unresolved)
        if missing.any() or unresolved.any():
            notes.append(f"表8 · 行业或截面不足 {missing.sum()} 只，历史或财报未核实 {unresolved.sum()} 只，"
                         "仅列已验证样本。请在 valuation.csv 查看 value_status。")
        if data.peer_n.isna().all() or (unresolved.any() and unresolved.sum()==data.pending_review.sum()):
            notes.append("⚠ 表8 缺少可完成核验的样本，候选数量未知。")
            extra["is_value"] = pd.NA
    except Exception as exc:
        # Optional data must never suppress a completed technical report or reuse yesterday's list.
        reason = f"估值数据不可用 · {type(exc).__name__} {str(exc)[:240]}"
        notes.append("⚠ 表8 "+reason+"。保留其余十一表，无法判断候选数量。")
        extra = pd.DataFrame({"is_value":pd.NA,"value_status":reason},index=df.index)
        for col in COLUMNS.split():
            if col not in df:
                extra[col] = np.nan
    df = df.join(extra)
    order = df[df.is_value.eq(1)].sort_values(
        ["recovery_pp","history_pct","peer_pct","code"],ascending=[False,True,True,True])
    return df, order.head(top)
