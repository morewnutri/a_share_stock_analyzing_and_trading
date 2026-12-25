from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from ashare8 import classic, models
from ashare8.__main__ import scan
from ashare8.backup import Feed, DAILY, eastmoney, verify_backup
from ashare8.data import Feed as Primary, EmptyData, cached
from ashare8.screen import NAMES, describe, rank
from test_screen import DAYS, CODE, early, raw, bars, Offline

DAY = str(DAYS[-1].date())


def snapshot():
    return pd.DataFrame([dict(code=CODE, date=DAY, adjustflag="3", isST="0",
                              tradestatus="1", volume="120000", amount="1200000")])


def payload(code=CODE):
    klines = [f"{d.date()},10,10,11,9,1200,1200000,20,0,0,2.51" for d in DAYS]
    return io.BytesIO(json.dumps({"rc":0,"data":{"code":code[3:],"market":int(code.startswith("sh")),
                                               "klines":klines}}).encode())


def fixture():
    with patch("ashare8.backup.urlopen",return_value=payload()):
        return eastmoney(CODE,DAYS)


class BackupTests(unittest.TestCase):
    def test_prices_use_only_verified_backup(self):
        with TemporaryDirectory() as tmp, patch.object(Primary,"history",side_effect=TimeoutError("slow")), \
                patch("ashare8.backup.urlopen",return_value=payload()) as url:
            feed = Feed(None,tmp)
            feed.context, feed.day, feed.daily = Path(tmp), DAY, snapshot()
            hist = cached(feed,tmp,CODE,DAYS)
            args = parse_qs(url.call_args.args[0].full_url.split("?")[1])
            self.assertEqual(args["fqt"],["1"])
            self.assertEqual(args["secid"],["0.002832"])
            self.assertEqual(hist.volume.iloc[0],120000)
            self.assertAlmostEqual(hist.turnover.iloc[-1],2.51)
            self.assertEqual(describe(hist,CODE[3:],"示例",{})["source"],"eastmoney")
            self.assertFalse((Path(tmp)/"qfq-v1").exists())

    def test_empty_daily_history_and_recovery(self):
        with TemporaryDirectory() as tmp, patch.object(Primary,"history",side_effect=[
                EmptyData("empty"),raw(early())]), patch("ashare8.backup.urlopen",return_value=payload()) as url:
            feed = Feed(None,tmp)
            feed.day, feed.daily, feed.context = DAY, snapshot(), Path(tmp)
            self.assertEqual(cached(feed,tmp,CODE,DAYS).attrs["provider"],"eastmoney")
            self.assertNotIn("provider",cached(feed,tmp,CODE,DAYS).attrs)
            self.assertEqual(url.call_count,1)

    def test_wrong_market_or_symbol(self):
        for code in ("sh.002832","sz.000001"):
            with patch("ashare8.backup.urlopen",return_value=payload(code)), self.assertRaises(ValueError):
                eastmoney(CODE,DAYS)

    def test_bad_backup_rejected(self):
        f = fixture()
        ref = snapshot()
        for bad in (ref.assign(isST="1"),ref.assign(tradestatus="0"),ref.assign(amount=100),
                    ref.assign(volume=1000),ref.assign(code="sz.000001"),ref.assign(date="2020-01-01"),
                    pd.concat([ref,ref.assign(isST="1")])):
            with self.assertRaises(ValueError):
                verify_backup(f,CODE,DAYS,bad)
        wrong = f.copy()
        wrong.attrs["fqt"] = 0
        for bad in (f.iloc[:-1],f.drop(125),f.assign(high="0"),f.assign(volume=0),wrong):
            with self.assertRaises(ValueError):
                verify_backup(bad,CODE,DAYS,ref)

    def test_primary_risk_never_overridden(self):
        with TemporaryDirectory() as tmp, patch("ashare8.backup.urlopen") as url:
            feed = Feed(None,tmp)
            feed.day, feed.daily, feed.context = DAY, snapshot(), Path(tmp)
            for bad in (raw(early()).assign(isST="1"),raw(early()).assign(tradestatus="0"),
                        raw(early()).assign(adjustflag="3"),raw(early()).drop(175)):
                with patch.object(Primary,"history",return_value=bad), self.assertRaises(ValueError):
                    cached(feed,tmp,CODE,DAYS)
            url.assert_not_called()

    def test_index_and_cache(self):
        code = "sh.000001"
        with TemporaryDirectory() as tmp, patch("ashare8.backup.urlopen",return_value=payload(code)) as url:
            feed = Feed(None,tmp)
            feed.day, feed.context = DAY, Path(tmp)
            with patch.object(Primary,"history",side_effect=ConnectionError()):
                f = feed.history(code,DAYS,index=True)
            self.assertEqual(f.attrs["provider"],"eastmoney")
            self.assertEqual(parse_qs(urlsplit(url.call_args.args[0].full_url).query)["fqt"],["0"])
            primary = Offline().history(code,DAYS,True)
            with patch.object(Primary,"history",return_value=primary):
                feed.history(code,DAYS,True)
            feed.offline = True
            np.testing.assert_allclose(feed.history(code,DAYS,True).close.astype(float),primary.close)
            self.assertEqual(url.call_count,1)

    def test_offline_snapshot_is_date_bound(self):
        dates = pd.date_range(end=DAY,periods=431)
        cal = pd.DataFrame(dict(calendar_date=dates,is_trading_day=(dates.weekday<5).astype(int)))
        with TemporaryDirectory() as tmp:
            first = Feed(None,tmp)
            with patch.object(Primary,"get",side_effect=[cal,snapshot()]):
                first.sessions(DAY)
                first.prepare(DAY)
            second = Feed(None,tmp)
            second.offline = True
            self.assertEqual(second.sessions(DAY)[-1],DAYS[-1])
            self.assertTrue(second.get(DAILY,date=DAY).equals(snapshot()))
            with self.assertRaises(ValueError):
                second.get(DAILY,date="2025-03-30")
            with self.assertRaises(ConnectionError):
                second.sessions("2025-04-01")
            second.refresh = True
            with self.assertRaises(ConnectionError):
                second.sessions(DAY)


class RankingTests(unittest.TestCase):
    def test_no_chip_or_turnover_points(self):
        r = describe(bars(early()),CODE[3:],"示例",{},classic=True)
        boost = dict(r,chip_valid=1,chip_concentration70_pct=1,chip_profit_ratio_pct=85,
                     chip_peak_band_share_pct=50,chip_peak_distance_pct=1,chip_coverage_pct=99,
                     chip_cost85=9,chip_avg_cost=10,turnover_ratio_20=3,pre_turnover_bonus=12)
        for score in [classic.score_pre_breakout,classic.score_breakout_start,classic.score_uptrend]:
            self.assertEqual(score(r),score(boost))
        for score in (classic.score_low_volume_spike,models.score_low_volume_spike):
            self.assertEqual(score(dict(r,low_volume_ratio_3d=2,low_turnover_ratio_3d=2)),
                             score(dict(r,low_volume_ratio_3d=2,low_turnover_ratio_3d=np.nan)))
        # Tied technical scores and volume. Compare relative slopes, not yuan.
        for classic_mode in (True,False):
            rich = dict(boost, code="000001", price_slope_pct=.1, close_slope_5=5)
            cheap = dict(r, code="000002", price_slope_pct=.2, close_slope_5=1)
            _, tables = rank([rich,cheap],classic=classic_mode)
            self.assertEqual(tables[NAMES[2]].code.tolist(),["000002","000001"])

    def test_chips_after_top_and_optional_failure(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch("ashare8.__main__.universe",return_value=({CODE:"样例"},[])), \
                patch("ashare8.__main__.calc_moving_chip_profile",side_effect=ValueError("bad")) as chips:
            for mode in (True,False):
                on = scan(Offline(),tmp,classic=mode)
                off = scan(Offline(),tmp,classic=mode,chips=False)
                for name in NAMES:
                    a,b = [pd.read_csv(next(p.glob("??_"+name+".csv"))) for p in [on,off]]
                    self.assertEqual(a.code.tolist(),b.code.tolist())
                self.assertIn("计算异常",(on/"report.html").read_text())
            self.assertEqual(chips.call_count,2)

    def test_styled_report_and_chips_on_off(self):
        class Twin(Offline):
            def history(self,code,days,index=False):
                return super().history(code,days,True) if index else raw(early(),code)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch("ashare8.__main__.universe",return_value=({CODE:"样例","sh.600000":"另一只"},[])):
            on,off = [scan(Twin(),tmp,chips=b) for b in (True,False)]
            html = (on/"report.html").read_text()
            self.assertNotIn('class="dataframe"',html)
            for css in ("color-scheme:light", "background:#fff!important", "tr:nth-child(even) td",
                        "tr:hover td", "background:#eef8ff!important", "background:#d9f7ed!important"):
                self.assertIn(css,html)
            a,b = [pd.read_csv(p/"all.csv") for p in (on,off)]
            self.assertEqual(a.chip_valid.sum(),2)
            self.assertEqual(b.chip_valid.sum(),0)
            cols = [k for k in a if not k.startswith("chip_")]
            pd.testing.assert_frame_equal(a[cols],b[cols],check_exact=True)
            for name in NAMES:
                x,y = [pd.read_csv(next(p.glob("??_"+name+".csv"))) for p in [on,off]]
                self.assertEqual(x.code.tolist(),y.code.tolist())

    def test_missing_base_not_zero(self):
        class Missing(Offline):
            def history(self,code,days,index=False):
                if index:
                    raise ConnectionError("offline")
                return super().history(code,days)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch("ashare8.__main__.universe",return_value=({CODE:"样例"},[])):
            p = scan(Missing(),tmp)
            summary = json.loads((p/"summary.json").read_text())
            for i in [4,6]:
                self.assertIsNone(summary["counts"][NAMES[i]])
                self.assertIn(NAMES[i]+" · 暂不可用",(p/"report.html").read_text())
            self.assertTrue(pd.read_csv(p/"all.csv").is_relative_defense.isna().all())

    def test_exact_four_percent(self):
        d = bars(np.full(len(DAYS),10.))
        d.loc[len(d)-1,["close","high","volume"]] = [10.4,12.,200.]
        r = describe(d,CODE[3:],"示例",{})
        self.assertEqual(models._low_spike_fail_reason(r),"")
