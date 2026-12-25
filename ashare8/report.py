"""Compact notebook HTML and complete, machine-readable audit exports."""
from html import escape
from pathlib import Path
import pandas as pd

from .screen import NAMES, FLAGS
from . import value, signals

LABELS = dict(source="日线来源", code="代码", name="名称", date="行情日", close="收盘(前复权)", pct_chg="日涨幅%",
              vol_ratio_20="量/前20均量", turnover_ratio_20="换手/前20均值", cross="当日金叉",
              break_gap="距前高%", first_break="本轮首破", break_days="连破天数", breakout_event="满足表2原条件",
              stage="阶段", chip_concentration70_pct="筹码集中70%", chip_cost50="成本中位估算",
              chip_profit_ratio_pct="获利盘估算%", chip_confidence="筹码质量", low_volume_ratio_3d="量/前3均量",
              low_turnover_ratio_3d="换手/前3均值", low_60_distance_pct="距60日低%",
              low_amplification_price_multiple="放大幅度/涨幅", defense_benchmark_name="基准",
              defense_excess_5d_pct="5日超额pp", defense_excess_10d_pct="10日超额pp",
              defense_down_day_win_rate="跌日跑赢比例", defense_mdd_advantage_pct="回撤优势pp",
              age="排列天数", phase="阶段说明", strict_days="连续同升日", first_date="排列起点",
              extended="涨幅偏大", gain60="60日涨幅%", gain20="20日涨幅%", bias20="MA20偏离%",
              old_rank="原强度名次", new_rank="新名次", combo="组内综合分", legacy_strength="原强度",
              ma5="MA5", ma10="MA10", ma20="MA20", ma30="MA30", box_lo="下沿", box_hi="上沿",
              box_type="类型", box_width="宽度%", box_pos="位置%", inside="在箱比例%",
              legs="跨边次数", drift="中枢漂移/宽%", slope="拟合位移/宽%", recent="近3日同升数")
for key in FLAGS[:5]:
    LABELS["score_"+key] = "分数"
CHIP = "chip_cost50 chip_concentration70_pct chip_profit_ratio_pct chip_confidence"
FIELDS = [
    "score_pre_breakout cross vol_ratio_20 turnover_ratio_20 break_gap "+CHIP,
    "score_breakout_start first_break break_days break_gap vol_ratio_20 cross "+CHIP,
    "score_uptrend breakout_event first_break break_days break_gap vol_ratio_20 "+CHIP,
    "score_low_volume_spike low_60_distance_pct low_volume_ratio_3d low_turnover_ratio_3d low_amplification_price_multiple",
    "score_relative_defense defense_benchmark_name defense_excess_5d_pct defense_excess_10d_pct defense_down_day_win_rate defense_mdd_advantage_pct",
    "phase first_date age strict_days recent extended bias20 gain20 gain60 old_rank ma5 ma10 ma20 ma30",
    "phase age extended bias20 gain20 gain60 combo defense_benchmark_name defense_excess_10d_pct",
    value.COLUMNS,
    *signals.FIELDS,
]
METHODS = [
    "收盘高于 MA20、MA30，MA20 近5日斜率为正，DIF > DEA。剔除表2和表3。量比用此前20日，表1–3筹码仅展示。",
    "表1剔除前的条件加 DIF > 0、收盘严格超过此前20日最高价。表3优先。首破指前一日未突破。完整事件见 breakout.csv。",
    "收盘高于 MA20、MA30，MA10 > MA20 > MA30，DIF > DEA 且 DIF > 0。可同时触发突破事件。",
    "距60日低点≤12%且处于下方30%，涨幅(0,4%]，量或换手≥前3日均值1.5倍，放大幅度/涨幅≥15。只计较强者。",
    "沪对上证、深对深成指。基准收盘<EMA10、EMA5<EMA10，5日≤−1%或10日≤−2%，且10日至少3天下跌，个股5日超额≥1个百分点、10日超额≥3个百分点，跌日跑赢≥60%，10日收益≥−3%，收盘≥EMA10，相对强度EMA5>EMA10，指数跌日平均超额≥0。回撤用于评分。",
    "MA5 > MA10 > MA20 > MA30 且四线今日均上升。排列按顺序连续计数，起点未知为下限。先区分偏热，再按初排、延续、近期重排、成熟、起点未知排列。组内优先近3日多次同升，再看天数和相对涨幅。",
    "取表5、6截榜前交集。先分偏热、阶段和同升确认，再按抗跌60%与原强度40%排序。",
    value.METHOD,
]

ORIGINAL = [
    "收盘高于 MA20、MA30，MA20 近5日斜率为正，DIF > DEA。剔除表2和表3。量与换手均值含当日，表1–3按技术与成交量评分，筹码与换手不计分。",
    "表1剔除前的条件加 DIF > 0、收盘达到或超过此前20日最高价。表3优先。完整事件见 breakout.csv。",
    METHODS[2], METHODS[3].replace("只计较强者。","量与换手只计较强者，另看温和涨幅和量价背离。"),
    METHODS[4]+"保留原5日相对强度加分。",
    "MA5 > MA10 > MA20 > MA30 且四线今日均上升。原强度按当日涨速40、间距30、近5日趋势30排序，初排名次仅供对照。",
    "取表5、6截榜前交集。按抗跌60%与原强度40%排序。",
    value.METHOD,
]


def write_report(root, df, tables, audit, notes, top, classic=False, giant=signals.DEFAULT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    def save(frame, name):
        frame.to_csv(root/name, encoding="utf-8-sig", index=False)
    labels = {**LABELS, **value.LABELS, **signals.LABELS}
    methods = [*(ORIGINAL if classic else METHODS), *signals.methods(giant)]
    for j in range(3):
        methods[j] += " 同分依次看量比、收盘斜率/收盘价（降序）、代码（升序）。"
    if classic:
        labels.update(vol_ratio_20="量/含当日20均量",turnover_ratio_20="换手/含当日20均值",new_rank="初排名次")
    save(df, "all.csv")
    audit_cols = ["code","name","date","value_status","is_value"]+value.COLUMNS.split()
    audit_cols += "industryclassification updatedate covered positive peer_yield cheap_peer price_turn profit profit_base prior_pub ma10 close bias20".split()
    save(df.reindex(columns=audit_cols),"valuation.csv")
    save(df[df.breakout_event.eq(1)], "breakout.csv")
    save(df[df.is_bull_ma.eq(1)].sort_values("old_rank" if classic else "new_rank"), "alignment.csv")
    save(pd.DataFrame(audit, columns=["code", "name", "reason"]), "excluded.csv")
    html = ['''<meta charset="utf-8"><style>
.a8{color-scheme:light;font:14px/1.6 system-ui;padding:16px}
.a8,.a8 section,.a8 table,.a8 tbody,.a8 table tbody tr,.a8 table tbody tr td,.a8 table tbody tr th{
 background:#fff!important;color:#153858!important;box-shadow:none!important}
.a8 section{overflow:auto;max-height:76vh}.a8 table{border-collapse:collapse;font-size:13px;white-space:nowrap}
.a8 td,.a8 th{padding:6px 9px;text-align:right;border:0}
.a8 table thead tr,.a8 table thead tr th{background:#d7efff!important;color:#12446b!important}
.a8 thead th{position:sticky;top:0;z-index:1}
.a8 table tbody tr:nth-child(even),.a8 table tbody tr:nth-child(even) td,.a8 table tbody tr:nth-child(even) th{background:#eef8ff!important}
.a8 table tbody tr:hover,.a8 table tbody tr:hover td,.a8 table tbody tr:hover th{background:#d9f7ed!important}
.a8 h2,.a8 h3,.a8 p{color:#17496a!important;background:#fff!important}
.a8 h3{margin:26px 0 4px}
.a8 p{margin:4px 0 10px}</style><div class="a8"><h2>沪深主板 · 十二表观察</h2>''']
    html.extend("<p>"+escape(str(n))+"</p>" for n in notes)
    html.append("<p>涨幅偏大指 MA20 正偏离≥8%、20日涨幅≥15% 或60日涨幅≥30%，满足其一。阈值为研究参数。缺失项显示 — 。</p>")
    for field, title in [("old_rank", "旧强度"), ("new_rank","新排序")]:
        group = df[df[field].le(top)]
        if len(group):
            html.append(f"<p>表6 · {title} 前{len(group)}　排列天数中位 {group.age.median():.1f}　"
                        f"MA20偏离中位 {group.bias20.median():.2f}%　涨幅偏大 {group.extended.sum()} 只</p>")
    for i, (name, flag, method, cols) in enumerate(zip(NAMES, FLAGS, methods, FIELDS, strict=True), 1):
        print(f"表{i} {name} · 选股条件　{method}", flush=True)
        frame = tables[name]
        if classic and i==6:
            cols = "legacy_strength new_rank "+cols
        save(frame, f"{i:02}_{name}.csv")
        total = df["is_"+flag].sum()
        if i in (5,7) and not df.defense_data_status.eq("OK").any():
            html.append(f"<h3>{i}　{name} · 暂不可用</h3><p>缺少可对齐的基准指数。</p><p>{escape(method)}</p>")
            continue
        if i==8 and df.is_value.isna().all():
            warning = next((n for n in reversed(notes) if n.startswith("⚠ 表8")), "估值数据不可用")
            html.append(f"<h3>8　{name} · 暂不可用</h3><p>{escape(warning)}</p><p>{escape(method)}</p>")
            continue
        limited = (i in (5,7) and not df.defense_data_status.eq("OK").all()) or (i==8 and df.is_value.isna().any())
        scope = "已核实样本中" if limited else ""
        html.append(f"<h3>{i}　{name} · {scope}合格 {total} / 展示 {len(frame)}</h3><p>{escape(method)}</p>")
        if frame.empty:
            html.append("<p>无入榜记录，请结合上方数据覆盖与基准状态解读。</p>")
            continue
        out = frame[("code name date close pct_chg "+cols+" source").split()].copy()
        out["source"] = out.source.replace({"baostock":"BaoStock", "eastmoney":"东方财富"})
        if "age" in out:
            out["age"] = [("≥" if lb else "")+str(a) for a,lb in zip(out.age,frame.age_lower_bound)]
        out = out.rename(columns=labels)
        out.insert(0, "名次", range(1,len(out)+1))
        rendered = out.to_html(index=False, border=0, na_rep="—", escape=True,
                               float_format=lambda x:f"{x:.2f}")
        # Avoid notebook hosts' dark .dataframe rules in addition to explicit cell colors.
        html.append("<section>"+rendered.replace('class="dataframe"', 'class="screen-table"', 1)+"</section>")
    html.append("</div>")
    (root/"report.html").write_text("\n".join(html), encoding="utf-8")
