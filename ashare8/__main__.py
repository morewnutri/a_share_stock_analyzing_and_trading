import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

from .data import Feed, cached, cutoff, universe, validate, SHANGHAI
from .models import INDEX_DEFINITIONS, BENCHMARK_MODE
from .screen import describe, rank
from .report import write_report
from .chips import calc_moving_chip_profile


def scan(feed, dest, as_of=None, top=30, refresh=False, chips=True):
    root = Path(dest)
    end = cutoff(as_of=as_of)
    days = feed.sessions(end)
    t = days[-1].date().isoformat()
    print("收盘数据目标日", t, flush=True)
    snapshot = feed.get("query_all_stock", day=t)
    pool, audit = universe(snapshot, feed.get("query_stock_basic"), days[-1])
    notes = [f"上海时间 {datetime.now(SHANGHAI):%Y-%m-%d %H:%M} 开始 · 日历截止 {end} · 目标交易日 {t} · BaoStock 前复权日线"]
    indices = {}
    for key in (["csi300"] if BENCHMARK_MODE == "csi300" else ["sh","sz"]):
        info = INDEX_DEFINITIONS[key]
        code = info["baostock"]
        try:
            indices[key] = validate(feed.history(code, days, index=True), code, days, index=True)
        except Exception as err:
            notes.append(f"{info['name']} 不可用，相关表5、7缺数据 · {err}")
    rows, failures, consecutive = [], 0, 0
    print(f"待核对 {len(pool)} 只，按日缓存，支持中断重跑", flush=True)
    for i, (symbol, name) in enumerate(sorted(pool.items()),1):
        try:
            hist = cached(feed, root/"cache", symbol, days, refresh)
        except ValueError as err:
            audit.append((symbol, name, str(err)))
            if str(err) not in ("历史不足120日", "近120日有停牌或状态缺失","ST、停牌或状态不明"):
                failures += 1
                consecutive += 1
        except (OSError, RuntimeError) as err:
            failures += 1
            consecutive += 1
            audit.append((symbol, name, str(err)))
        else:
            consecutive = 0
            rows.append(describe(hist, symbol[3:], name, indices))
        if consecutive >= 15:
            raise RuntimeError(f"连续取数或校验失败，停止排名。最近原因 {audit[-1]}")
        if i % 100 == 0:
            print(f"{i}/{len(pool)}　通过 {len(rows)}　异常 {failures}", flush=True)
    if not rows or failures > .05*len(pool) or len(rows) < .70*len(pool):
        root.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(audit, columns=["code","name","reason"]).to_csv(root/"failed.csv", index=False)
        raise RuntimeError("异常超过5%或有效覆盖不足70%，停止发布。见 failed.csv")
    df, tables = rank(rows, top)
    notes.append(f"清单初筛通过 {len(pool)} · 可计算 {len(df)} · 排除或待核查 {len(audit)} · 行情异常 {failures} · 明细见 excluded.csv")
    if failures or any(a[2]=="目标日清单缺失" for a in audit):
        notes.append("⚠ 数据不完整，名次仅在通过核查的样本内有效。")
    for key in indices:
        part = df[df.defense_benchmark_key.eq(key) & df.defense_data_status.eq("OK")]
        if len(part):
            r = part.iloc[0]
            notes.append(f"{r.defense_benchmark_name} {r.defense_benchmark_date} · 5日 {r.defense_index_5d_pct:.2f}% · 10日 {r.defense_index_10d_pct:.2f}% · 回调条件 {'满足' if r.defense_index_pullback else '未满足'} · 对齐 {len(part)}")
    # Calculate expensive side data only after all rankings are final.
    selected = sorted(set().union(*(set(f.index) for f in list(tables.values())[:3])))
    for col in ["chip_cost50","chip_concentration70_pct","chip_profit_ratio_pct"]:
        df[col] = np.nan
    df["chip_confidence"] = pd.Series("未计算", index=df.index, dtype=object)
    if chips:
        for idx in selected:
            code = df.at[idx, "code"]
            symbol = ("sh." if code.startswith("6") else "sz.")+code
            d = cached(feed, root/"cache", symbol, days)
            d["chip_center_source"] = "ohlc4"
            result = calc_moving_chip_profile(d, "baostock", "baostock", "forward_adjusted")
            for k,v in result.items():
                if k not in df:
                    df[k] = "" if isinstance(v,str) else np.nan
                df.at[idx,k] = v
        notes.append(f"表1–3展示样本 {len(selected)} 只，筹码覆盖达标 {int(df.get('chip_valid',pd.Series(dtype=float)).sum())} 只。四价均值近似，不参与排名。")
    else:
        notes.append("已关闭筹码估算，排序保持不变。")
    tables = {k:df.loc[v.index] for k,v in tables.items()}
    folder = root/t
    notes.append(f"上海时间 {datetime.now(SHANGHAI):%Y-%m-%d %H:%M} 完成 · 筛选结果仅供研究")
    write_report(folder, df, tables, audit, notes, top)
    print("输出", folder.resolve())
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest",default="ashare8_output")
    parser.add_argument("--as-of",help="按此自然日或此前最近完整交易日筛选")
    parser.add_argument("--top",type=int,default=30)
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--no-chips",action="store_true")
    args = parser.parse_args()
    if args.top <= 0:
        parser.error("top 必须为正")
    import baostock
    feed = Feed(baostock)
    feed.login()
    try:
        folder = scan(feed, args.dest, args.as_of, args.top, args.refresh, not args.no_chips)
        (Path(args.dest)/"last_run.txt").write_text(folder.name,encoding="utf-8")
    finally:
        feed.logout()


if __name__ == "__main__":
    main()
