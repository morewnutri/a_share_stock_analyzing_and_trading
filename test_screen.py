import unittest
from unittest.mock import patch
from datetime import datetime
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

from ashare8 import models as m
from ashare8.screen import rank, describe, alignment, range_metrics
from ashare8.data import validate, universe, cached, cutoff, SHANGHAI
from ashare8.chips import calc_moving_chip_profile
from ashare8.__main__ import scan
from ashare8.trace import trace

DAYS = pd.bdate_range(end="2025-03-31", periods=200)
CODE = "sz.002832"


def raw(c, code=CODE):
    return pd.DataFrame(dict(date=DAYS, code=code, open=c, close=c, high=c+.01, low=c-.01,
                             volume=100., amount=c*100, turn="3", tradestatus="1", isST="0",
                             adjustflag="2"))


def bars(c):
    return validate(raw(c), CODE, DAYS)


def early(n=3):
    return np.r_[np.full(200-n,10.),10.+np.arange(1,n+1)*.06]


def row(c, short="002832"):
    return describe(bars(c), short, "示例", {})


class Offline:
    def sessions(self,end):
        return DAYS

    def get(self, *args, **kwargs):
        return None

    def history(self, code, days, index=False):
        if index:
            return pd.DataFrame(dict(code=code, date=DAYS, close=np.linspace(18,10,len(DAYS))))
        return raw(early(4) if code == CODE else 10+np.sin(np.arange(200)*np.pi/6)*.55, code)


class Tests(unittest.TestCase):
    def test_cutoff(self):
        self.assertEqual(cutoff(datetime(2025,3,31,14,tzinfo=SHANGHAI)), "2025-03-30")
        self.assertEqual(cutoff(datetime(2025,3,31,18,15,tzinfo=SHANGHAI)), "2025-03-31")
        with self.assertRaises(ValueError):
            cutoff(datetime(2025,3,31,14,tzinfo=SHANGHAI), "2025-03-31")

    def test_bad_data(self):
        sample = raw(early())
        for bad in (sample.iloc[:-1], sample.drop(index=180), sample.assign(isST="1"),
                    sample.assign(amount=0), sample.assign(high=0), sample.assign(low=20),
                    sample.assign(adjustflag="3"), sample.assign(tradestatus="0"),
                    sample.assign(code="sz.000000"), sample.assign(volume=np.inf),
                    pd.concat([sample,sample.tail(1).assign(volume=50)])):
            with self.subTest():
                with self.assertRaises(ValueError):
                    validate(bad,CODE,DAYS)
        self.assertEqual(len(validate(pd.concat([sample,sample.tail(1)]),CODE,DAYS)),200)

    def test_universe(self):
        codes = ["sh.600%03d"%i for i in range(1000)]+["sz.002%03d"%i for i in range(1000)]+["sz.000001"]
        snap = pd.DataFrame(dict(code=codes, tradeStatus="1", code_name="示例"))
        basic = pd.DataFrame(dict(code=codes, type="1", status="1", ipoDate="2010-01-01", outDate=""))
        snap.loc[:1,"code_name"] = ["奇信退","*ST测试"]
        snap.loc[2,"tradeStatus"] = ""
        basic.loc[3:4,"outDate"] = ["2024-01-01","2025-12-01"]
        basic.loc[3:4,"status"] = "0"
        pool, audit = universe(snap,basic,DAYS[-1])
        self.assertEqual(len(audit),4)
        self.assertIn(codes[4],pool)
        with self.assertRaises(ValueError):
            universe(snap.iloc[:1000], basic, DAYS[-1])

    def test_stale_cache(self):
        with TemporaryDirectory() as tmp:
            cached(Offline(),tmp,CODE,DAYS)
            path = next(Path(tmp).rglob("*.gz"))
            raw(early()).iloc[:-1].to_csv(path,index=False)
            self.assertEqual(cached(Offline(),tmp,CODE,DAYS).date.iloc[-1],DAYS[-1])

    def test_age_not_slope(self):
        c = np.linspace(10,12,200)
        c[-2] = c[-7]-.001
        r = row(c)
        self.assertEqual(r["strict_days"],1)
        self.assertGreater(r["age"],100)
        self.assertTrue(r["age_lower_bound"])
        self.assertFalse(r["first_date"])

    def test_age_and_heat(self):
        new = row(early(3))
        hot = row(early(3)*np.r_[np.ones(197),[1.06,1.14,1.22]], "000002")
        stale = row(np.linspace(10,12,200), "000003")
        self.assertEqual(new["age"],3)
        self.assertTrue(hot["extended"])
        df, tables = rank([hot,stale,new])
        self.assertEqual(tables["多头排列"].code.tolist(), ["002832","000003","000002"])
        self.assertEqual(df.loc[df.old_rank.eq(1),"code"].iloc[0],"000002")

    def test_reentry(self):
        d = m.compute_indicators(bars(early(15)))
        d.loc[196,"ma5"] = 9
        out = alignment(d)
        self.assertEqual(out["age"],3)
        self.assertEqual(out["phase"],"近期重新排列")

    def test_box(self):
        x = 10 + np.sin(np.arange(200)*np.pi/6)*.55
        good = range_metrics(bars(x))
        self.assertEqual(good["is_range"],1)
        x[-1] = 12
        broken = range_metrics(bars(x))
        self.assertEqual(broken["box_hi"],good["box_hi"])
        self.assertEqual(broken["is_range"],0)
        for c in [np.linspace(12,10,200),np.full(200,10.),np.linspace(10,13,200)]:
            self.assertEqual(range_metrics(bars(c))["is_range"],0)

    def test_scoring(self):
        d = bars(early(2))
        d.loc[199,"volume"] = 150
        r = describe(d,"002832","示例",{})
        self.assertAlmostEqual(r["vol_ratio_20"],1.5)
        self.assertEqual(m.score_pre_breakout(r),m.score_pre_breakout(dict(r,chip_valid=1,pre_turnover_bonus=12)))
        self.assertEqual(m.score_low_volume_spike(r),m.score_low_volume_spike(dict(r,low_turnover_ratio_3d=1.5)))
        d.loc[100,"turnover"] = np.nan
        self.assertEqual(calc_moving_chip_profile(d)["chip_confidence"],"incomplete")
        self.assertNotEqual(calc_moving_chip_profile(bars(early()),"test","derived","forward_adjusted")["chip_confidence"],"high")

    def test_stage(self):
        d = bars(early(3))
        r = describe(d,"002832","示例",{})
        df, tables = rank([r])
        self.assertEqual(df.breakout_event.iloc[0],1)
        self.assertEqual(df.stage.iloc[0],"uptrend")
        self.assertEqual(df.is_breakout_start.iloc[0],0)
        self.assertEqual(df.break_days.iloc[0],3)
        self.assertTrue(tables["逆势抗跌"].empty)
        d.loc[199,"close"] = d.high.iloc[-2]
        self.assertEqual(m.compute_indicators(d).breakout_prev_high_20.iloc[-1],0)

    def test_intersection_before_cut(self):
        # A tops defense only, B tops MA only, C qualifies for both.
        b = row(early(3),"000002")
        c = describe(bars(early(4)),"000003","C",{"sz":Offline().history("sz.399001",DAYS,True)[["date","close"]]})
        a = dict(c,code="000001",strict_today=False,bull_ma5_daily_rise_pct=-1.,defense_excess_10d_pct=50)
        _, tables = rank([a,b,c],top=1)
        self.assertEqual([x.code.iloc[0] for x in list(tables.values())[4:7]],["000001","000002","000003"])

    def test_feed_schema_and_calendar(self):
        from ashare8.data import Feed
        class Result:
            fields = ["code","tradestatus","code_name"]
            error_code = "0"
            day = "2025-03-31"
            records = [["sz.002832","1","示例"]]
            def next(self):
                return bool(self.records)
            def get_row_data(self):
                return self.records.pop()
        class SDK:
            def query_all_stock(self,day):
                return Result()
        snap = Feed(SDK()).get("query_all_stock",day="2025-03-31")
        self.assertEqual(snap.tradeStatus.iloc[0],"1")
        f = Feed(None)
        dates = pd.date_range(end=DAYS[-1],periods=431)
        f.get = lambda *a,**kw:pd.DataFrame(dict(calendar_date=dates,is_trading_day=(dates.weekday<5).astype(int)))
        self.assertEqual(f.sessions("2025-03-31")[-1],DAYS[-1])
        with self.assertRaises(ValueError):
            f.sessions("2025-04-01")

    def test_missing_chip(self):
        with TemporaryDirectory() as tmp, patch("ashare8.__main__.universe",return_value=({CODE:"示例"},[])):
            folder = scan(Offline(),tmp,chips=False)
            self.assertEqual(pd.read_csv(folder/"alignment.csv").old_rank.iloc[0],1)

    def test_report(self):
        with TemporaryDirectory() as tmp, patch("ashare8.__main__.universe",return_value=({CODE:"<示例>","sh.600000":"震荡"},[])):
            folder = scan(Offline(),tmp)
            self.assertEqual(len(list(folder.glob("[0-9][0-9]_*.csv"))),12)
            html = (folder/"report.html").read_text()
            self.assertIn("低估修复观察",html)
            self.assertIn("估值数据不可用",html)
            self.assertIn("&lt;示例&gt;",html)
            self.assertIn("high",html)
            self.assertEqual(len(pd.read_csv(folder/"alignment.csv")),1)
            self.assertGreater(len(trace(Offline(),CODE,"2025-03")),15)


if __name__ == "__main__":
    unittest.main()
