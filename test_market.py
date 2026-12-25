import io
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from ashare8.backup import Feed, DAILY
from ashare8.__main__ import scan
from ashare8.data import Feed as Primary, IncompletePool, timeout
from ashare8.market import _closed_quote, _quotes, sina_names

DAY = "2026-12-25"
CODES = ([f"sh.600{i:03d}" for i in range(1000)] +
         [f"sh.601{i:03d}" for i in range(600)] +
         [f"sz.000{i:03d}" for i in range(1000)] +
         [f"sz.002{i:03d}" for i in range(593)])


def quote(day=DAY, t="15:01:00", name="股票", vol="1200"):
    fields = ["0"]*33
    fields[0], fields[3], fields[8], fields[9] = name,"10",vol,"12000"
    fields[30:32] = [day,t]
    return ",".join(fields)


class Recovery(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.feed = Feed(None,folder.name)
        self.feed.context = Path(folder.name)
        self.feed.day = DAY
        self.full = pd.DataFrame(dict(code=CODES, code_name="股票", tradeStatus="1"))
        self.basic = pd.DataFrame(dict(code=CODES,code_name="股票",type="1",ipoDate="2010-01-01",outDate="",status="1"))
        self.daily = pd.DataFrame(dict(code=CODES,date=DAY,tradestatus="1",isST="0",adjustflag="3"))
        self.short = [self.full.iloc[:806], self.basic.iloc[:1700]]
        login = patch.object(self.feed,"login")
        self.logins = login.start()
        self.addCleanup(login.stop)

    def test_clean_cache_through_report(self):
        # Use the real sessions() path: the calendar creates the cutoff
        # directory, but the nested day directory does not yet exist.
        dates = pd.date_range(end=DAY,periods=431)
        calendar = pd.DataFrame(dict(calendar_date=dates,is_trading_day=(dates.weekday<5).astype(int)))
        days = dates[dates.weekday<5][-240:]
        snapshot = self.full.copy()
        snapshot.loc[1:,"tradeStatus"] = "0"  # one tradable fixture keeps the scan small
        def query(func,*args,**kwargs):
            if func == "query_history_k_data_plus":
                return pd.DataFrame(dict(code=args[0], date=days, open=10., high=11., low=9., close=10.,
                                         volume=1000., amount=10000., turn="2", adjustflag="2",
                                         isST="0", tradestatus="1"))
            if func == "query_stock_industry":
                raise ConnectionError("no valuation fixture")
            return {"query_trade_dates":calendar, "query_all_stock":snapshot,
                    "query_stock_basic":self.basic, DAILY:self.daily}[func]

        root = self.feed.context/"ashare8_output"
        feed = Feed(None,root/"cache")
        pair = feed.root/DAY/DAY/"verified-pool-v2.json.gz"
        self.assertFalse(pair.parent.exists())
        with patch.object(Primary,"get",side_effect=query), patch("ashare8.__main__.cutoff",return_value=DAY):
            folder = scan(feed,root)
        self.assertTrue(pair.is_file())
        self.assertTrue((folder/"report.html").is_file())
        summary = json.loads((folder/"summary.json").read_text())
        self.assertEqual((summary["day"],summary["valid"],len(summary["counts"])),(DAY,1,12))
        feed.offline = True
        feed.sessions(DAY)
        self.assertEqual(list(feed.stock_pool()[0]),[CODES[0]])
        self.assertEqual(feed.pool_source,"baostock_cache")

    def test_failed_cache_replace_preserves_previous_pair_and_live_pool(self):
        with patch.object(self.feed,"get",side_effect=[self.full,self.basic]):
            self.feed.stock_pool()
        path = self.feed.context/"verified-pool-v2.json.gz"
        previous = path.read_bytes()
        fresh = self.full.copy()
        fresh.loc[0,"code_name"] = "今日名称"
        with patch.object(self.feed,"get",side_effect=[fresh,self.basic]), \
             patch.object(Path,"replace",side_effect=OSError("write failed")):
            pool,_ = self.feed.stock_pool()
        self.assertEqual(pool[CODES[0]],"今日名称")
        self.assertIn("名单缓存写入失败",self.feed.notes[-1])
        self.assertEqual(path.read_bytes(),previous)
        self.assertEqual(list(path.parent.iterdir()),[path])

    def test_logged_806_of_1700_retry(self):
        with patch.object(self.feed,"get",side_effect=self.short+[self.full,self.basic]) as get:
            pool, audit = self.feed.stock_pool()
        self.assertEqual((len(pool),len(audit)),(3193,0))
        self.assertEqual(get.call_count,4)
        self.logins.assert_called_once()
        self.assertEqual(self.feed.pool_source,"baostock")

    def test_verified_cache_not_overwritten(self):
        with patch.object(self.feed,"get",side_effect=[self.full,self.basic]+2*self.short):
            self.feed.stock_pool()
            path = next(self.feed.context.glob("verified*"))
            before = path.read_bytes()
            pool, _ = self.feed.stock_pool()
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(len(pool),3193)
            self.assertEqual(self.feed.pool_source,"baostock_cache")

    def test_refresh_and_wrong_day_do_not_reuse(self):
        with patch.object(self.feed,"get",side_effect=[self.full,self.basic]):
            self.feed.stock_pool()
        for day, refresh in [(DAY,True),("2026-12-24",False)]:
            self.feed.day,self.feed.refresh = day,refresh
            with patch.object(self.feed,"get",side_effect=ConnectionError("offline")), \
                 patch("ashare8.market.sina_names",side_effect=IncompletePool("stale")), \
                 self.assertRaisesRegex(RuntimeError,"stale"):
                self.feed.stock_pool()

    def test_truncated_list_uses_daily_plus_basic(self):
        self.daily.loc[12,"isST"]="1"
        self.daily.loc[13,"tradestatus"]="0"
        self.basic.loc[14,"outDate"]="2026-06-01"
        replies = [self.full.iloc[:806],self.basic]*2+[self.daily]
        with patch.object(self.feed,"get",side_effect=replies) as get:
            pool, audit = self.feed.stock_pool()
        self.assertEqual(get.call_args.args[0],DAILY)
        self.assertEqual(self.feed.pool_source,"baostock_daily")
        self.assertEqual(len(pool),3190)
        self.assertEqual(set(x[0] for x in audit),set(CODES[12:15]))

    def test_sina_with_both_primary_lists_truncated(self):
        self.full.loc[9,"tradeStatus"]="0"
        self.basic.loc[10,"outDate"]="2025-11-25"
        self.daily.loc[11,"isST"]="1"
        names = dict.fromkeys(CODES,"正常")
        names[CODES[12]] = "*ST示例"
        names[CODES[13]] = "示例退"
        with patch.object(self.feed,"get",side_effect=[self.full.iloc[:806],self.basic.iloc[:1700]]*2+[self.daily,ConnectionError()]), \
             patch("ashare8.market.sina_names",return_value=names):
            pool, audit = self.feed.stock_pool()
        self.assertEqual(len(pool),3188)
        self.assertEqual(self.feed.pool_source,"sina")
        self.assertTrue(set(CODES[9:14]).isdisjoint(pool))
        self.assertFalse(list(self.feed.context.glob("verified*")))

    def test_sina_only_needs_target_day_and_individual_bar_checks(self):
        with patch.object(self.feed,"get",side_effect=ConnectionError("timeouts")), \
             patch("ashare8.market.sina_names",return_value=dict.fromkeys(CODES,"正常")):
            pool,_ = self.feed.stock_pool()
        self.assertEqual(len(pool),3193)
        self.assertEqual(self.feed.pool_source,"sina")

    def test_bad_primary_record_cannot_be_overridden(self):
        conflict = pd.concat([self.full,self.full.iloc[:1].assign(tradeStatus="0")])
        with patch.object(self.feed,"get",side_effect=[conflict,self.basic]), \
             patch("ashare8.market.sina_names") as fallback,self.assertRaisesRegex(ValueError,"冲突"):
            self.feed.stock_pool()
        fallback.assert_not_called()

    def test_sina_parse_and_batch_integrity(self):
        symbols = ["sh600000","sh600001"]
        data = ('var hq_str_sh600000="'+quote()+'";\nvar hq_str_sh600001="";').encode("gb18030")
        with patch("ashare8.market.urlopen",return_value=io.BytesIO(data)):
            self.assertEqual(_quotes(symbols),[(symbols[0],quote()),(symbols[1],"")])
        with patch("ashare8.market.urlopen",return_value=io.BytesIO(data.splitlines()[0])), \
             self.assertRaises(IncompletePool):
            _quotes(symbols)
        for bad in ["",quote("2026-12-24"),quote(t="14:59:59"),quote(vol="0"),quote(vol="nan")]:
            self.assertIsNone(_closed_quote(bad,DAY))

    def test_all_code_ranges_and_stale_quotes(self):
        valid = {code.replace(".","") for code in CODES}
        def fixture(symbols):
            return [(s,quote() if s in valid else quote("2024-01-01")) for s in symbols]
        with patch("ashare8.market._quotes",side_effect=fixture) as batch, patch("ashare8.market.time.sleep"):
            self.assertEqual(set(sina_names(DAY)),set(CODES))
            self.assertEqual(batch.call_count,30)
            with self.assertRaises(IncompletePool):
                sina_names("2026-12-24")

    def test_missing_names_with_historical_day(self):
        industry = self.full[["code","code_name"]].assign(updatedate="2026-12-20")
        with patch.object(self.feed,"get",side_effect=2*self.short+[self.daily,industry]), \
                patch("ashare8.market.sina_names") as sina:
            pool,_ = self.feed.stock_pool()
        self.assertEqual(self.feed.pool_source,"baostock_daily")
        self.assertEqual(len(pool),3193)
        sina.assert_not_called()

    def test_matching_short_lists_not_cached(self):
        short = [self.full.iloc[:2300],self.basic.iloc[:2300]]
        with patch.object(self.feed,"get",side_effect=short+[self.full,self.basic]):
            pool,_ = self.feed.stock_pool()
        self.assertEqual(len(pool),3193)
        self.logins.assert_called_once()

    def test_swallowed_timeout_detected(self):
        if not hasattr(signal,"SIGALRM"):
            self.skipTest("requires POSIX signals")
        with self.assertRaises(TimeoutError):
            with timeout() as progress:
                progress()
                try:
                    signal.raise_signal(signal.SIGALRM)
                except TimeoutError:
                    pass
