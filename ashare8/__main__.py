import argparse
import json
import tempfile
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

from .backup import Feed
from .data import cached, cutoff, universe, validate, SHANGHAI
from .models import INDEX_DEFINITIONS, BENCHMARK_MODE
from .screen import describe, rank, NAMES
from .report import write_report
from . import value, signals
from .chips import calc_moving_chip_profile, _empty_chip_result


def scan(feed, dest, as_of=None, top=30, refresh=False, chips=True, classic=True, giant=signals.DEFAULT):
    root = Path(dest)
    end = cutoff(as_of=as_of)
    print(f"1/4 核对上海交易日历 · 截至 {end}",flush=True)
    days = feed.sessions(end)
    t = days[-1].date().isoformat()
    print("收盘数据目标日", t, flush=True)
    print("2/4 核对交易证券名单和上市资料",flush=True)
    if hasattr(feed, "stock_pool"):
        pool, audit = feed.stock_pool()
    else:
        snapshot = feed.get("query_all_stock", day=t)
        pool, audit = universe(snapshot, feed.get("query_stock_basic"), days[-1])
    if hasattr(feed, "prepare"):
        feed.prepare(t)
    notes = [f"上海时间 {datetime.now(SHANGHAI):%Y-%m-%d %H:%M} 开始 · 日历截止 {end} · 目标交易日 {t} · 前复权日线"]
    indices, index_sources = {}, {}
    for key in (["csi300"] if BENCHMARK_MODE == "csi300" else ["sh","sz"]):
        info = INDEX_DEFINITIONS[key]
        code = info["baostock"]
        try:
            raw = feed.history(code, days, index=True)
            indices[key] = validate(raw, code, days, index=True)
            index_sources[key] = raw.attrs.get("provider", "baostock")
        except Exception as err:
            notes.append(f"{info['name']} 不可用，相关表5、7缺数据 · {err}")
    rows, failures, consecutive = [], 0, 0
    chip_inputs = {}
    print(f"3/4 待核对 {len(pool)} 只，按日缓存，支持中断重跑", flush=True)
    for i, (symbol, name) in enumerate(sorted(pool.items()),1):
        try:
            hist = cached(feed, root/"cache", symbol, days, refresh)
        except ValueError as err:
            audit.append((symbol, name, str(err)))
            if str(err) not in ("历史不足120日", "近120日有停牌","目标日ST"):
                failures += 1
                consecutive += 1
            else:
                consecutive = 0
        except (OSError, RuntimeError) as err:
            failures += 1
            consecutive += 1
            audit.append((symbol, name, str(err)))
        else:
            consecutive = 0
            row = describe(hist, symbol[3:], name, indices, classic, chips, giant)
            rows.append(row)
            if chips:
                # Retain only numerical inputs, not entire provider payloads.
                chip_inputs[row["code"]] = hist[["date","open","high","low","close","turnover","volume"]].copy()
        if consecutive and failures <= 5:
            print(f"行情核查失败 {symbol} · {audit[-1][-1]}",flush=True)
        if consecutive >= 15:
            root.mkdir(exist_ok=True, parents=True)
            pd.DataFrame(audit, columns=["code","name","reason"]).to_csv(root/"failed.csv", index=False)
            raise RuntimeError(f"连续取数或校验失败，停止排名。最近原因 {audit[-1]}")
        if i % 100 == 0:
            print(f"{i}/{len(pool)}　通过 {len(rows)}　异常 {failures}", flush=True)
    if not rows or failures > .05*len(pool) or len(rows) < .70*len(pool):
        root.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(audit, columns=["code","name","reason"]).to_csv(root/"failed.csv", index=False)
        raise RuntimeError(f"待查 {len(pool)}，有效 {len(rows)}，异常 {failures}。异常超过5%或有效覆盖不足70%，停止发布。见 {root/'failed.csv'}")
    print(f"4/4 有效 {len(rows)} 只，计算十二表和输出明细",flush=True)
    df, tables = rank(rows, top, classic)
    notes.append(f"清单初筛通过 {len(pool)} · 可计算 {len(df)} · 排除或待核查 {len(audit)} · 行情异常 {failures} · 明细见 excluded.csv")
    if failures or any(a[2]=="目标日清单缺失" for a in audit):
        notes.append("⚠ 数据不完整，名次仅在通过核查的样本内有效。")
    for key in indices:
        part = df[df.defense_benchmark_key.eq(key) & df.defense_data_status.eq("OK")]
        if len(part):
            r = part.iloc[0]
            notes.append(f"{r.defense_benchmark_name} {r.defense_benchmark_date} · 5日 {r.defense_index_5d_pct:.2f}% · 10日 {r.defense_index_10d_pct:.2f}% · 回调条件 {'满足' if r.defense_index_pullback else '未满足'} · 对齐 {len(part)}")
    notes.extend(getattr(feed, "notes", []))
    sources = {str(k):int(v) for k,v in df.source.value_counts().items()}
    notes.append("日线来源 "+str(sources)+" · 指数来源 "+str(index_sources)+"。个股来源见各表及 all.csv。")
    if "eastmoney" in sources:
        notes.append("⚠ 东方财富按前复权请求并核对末日量额，复权算法、取整及换手口径可能与主源不同。")
    missing_index = ~df.defense_data_status.eq("OK")
    if missing_index.any():
        for key in ("is_relative_defense","is_defense_bull_combo"):
            df[key] = df[key].astype("Int64").mask(missing_index)
        notes.append(f"⚠ 表5、7 缺少可对齐基准 {missing_index.sum()} 只，仅统计已核实样本。")
    notes.append(("经典模式 · 表6原强度优先。" if classic else "初排模式 · 表6初排优先。") +
                 "表1–3仅按技术和成交量排序，表4量与换手取较强者。筹码仅展示。")
    selected = set().union(*(tables[n].index for n in NAMES[:3]))
    chip_rows = []
    for idx, r in df.iterrows():
        result = _empty_chip_result()
        result["chip_confidence"] = "未计算" if chips else "已关闭"
        if chips and idx in selected:
            d = chip_inputs[r.code]
            d["chip_center_source"] = "ohlc4"
            try:
                result = calc_moving_chip_profile(d, r.source, r.turnover_source, "forward_adjusted")
            except Exception as exc:
                result["chip_confidence"] = "计算异常"
                notes.append(f"⚠ {r.code} 筹码估算失败 · {str(exc)[:120]}")
        chip_rows.append(result)
    chip_inputs.clear()
    df = df.join(pd.DataFrame(chip_rows, index=df.index))
    if chips:
        notes.append(f"表1–3展示样本 {len(selected)} 只，筹码覆盖达标 {int(df.chip_valid.sum())} 只。四价均值近似。")
    else:
        notes.append("已关闭筹码估算，排序保持不变。")
    tables = {k:df.loc[v.index] for k,v in tables.items()}
    print("表8 核对同行、估值历史和财报",flush=True)
    df, tables[value.TITLE] = value.attach(feed, df, days, notes, top)
    tables = {name: tables[name] for name in NAMES}
    notes.append(signals.NOTE)
    # A failed or concurrent run must not change another report for the same day.
    (root/t).mkdir(parents=True,exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-",dir=root/t))
    notes.append(f"上海时间 {datetime.now(SHANGHAI):%Y-%m-%d %H:%M} 完成 · 筛选结果仅供研究")
    write_report(folder, df, tables, audit, notes, top, classic, giant)
    counts = {name:len(table) for name,table in tables.items()}
    if missing_index.all():
        counts[NAMES[4]] = counts[NAMES[6]] = None
    if df.is_value.isna().all():
        counts[value.TITLE] = None
    (folder/"summary.json").write_text(json.dumps(dict(day=t,valid=len(df),failures=failures,
        counts=counts,notes=notes,sources=sources,index_sources=index_sources,
        pool_source=getattr(feed, "pool_source", "baostock"),
        missing_benchmark=int(missing_index.sum())),ensure_ascii=False),encoding="utf-8")
    print("输出", folder.resolve())
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest",default="ashare8_output")
    parser.add_argument("--receipt",type=Path,help="给调用程序的本批次专用回执")
    parser.add_argument("--as-of",help="按此自然日或此前最近完整交易日筛选")
    parser.add_argument("--top",type=int,default=30)
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--no-chips",action="store_true")
    parser.add_argument("--early",action="store_true",help="前七表改用改进版，表6初排优先")
    parser.add_argument("--giant-body", type=float, default=signals.DEFAULT.body_pct)
    parser.add_argument("--giant-volume", type=float, default=signals.DEFAULT.volume_multiple)
    parser.add_argument("--giant-days", type=int, default=signals.DEFAULT.resistance_days)
    args = parser.parse_args()
    try:
        giant = signals.Giant(args.giant_body, args.giant_volume, args.giant_days)
    except ValueError as exc:
        parser.error(str(exc))
    if args.top <= 0:
        parser.error("top 必须为正")
    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    latest = dest/"last_run.txt"
    latest.unlink(missing_ok=True)
    import baostock
    print(f"Python {sys.version.split()[0]} · pandas {pd.__version__} · numpy {np.__version__} · BaoStock {getattr(baostock,'__version__','unknown')}",flush=True)
    print("连接 BaoStock",flush=True)
    feed = Feed(baostock, dest/"cache", args.refresh)
    feed.login()
    try:
        folder = scan(feed, args.dest, args.as_of, args.top, args.refresh, not args.no_chips, not args.early, giant)
        marker = folder/"complete.tmp"
        marker.write_text(str(folder.relative_to(dest)),encoding="utf-8")
        if args.receipt:
            with args.receipt.open("x",encoding="utf-8") as f:
                f.write(str(folder.relative_to(dest)))
        marker.replace(latest)
        print("Cell 2 计算完成",flush=True)
    finally:
        feed.logout()


if __name__ == "__main__":
    main()
