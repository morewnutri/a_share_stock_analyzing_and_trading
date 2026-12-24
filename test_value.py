from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from ashare8 import value
from ashare8.screen import rank, describe
from ashare8.__main__ import scan
from test_screen import Offline, DAYS, CODE, raw, bars, early


class Vendor(Offline):
    day = DAYS[-1]
    codes = [CODE]+[f"sz.{i:06d}" for i in range(1,11)]
    pub = "2025-03-28"
    profit = 105
    pe = 8.
    hist = 11.
    industry = "食品饮料"
    lag = -7.
    recovery = 2.
    stale = 0
    amount = 1.
    missing = False

    def get(self,method,*args,**kw):
        if method=="query_stock_industry":
            return pd.DataFrame(dict(code=self.codes,industry=self.industry,industryclassification="申万一级行业",
                                     updatedate=self.day-pd.Timedelta(days=self.stale)))
        if method=="query_daily_history_k_AStock":
            return pd.DataFrame(dict(code=self.codes,date=str(self.day.date()),adjustflag="3",tradestatus="1",isST="0",
                                     pettm=[self.pe]+[10]*5+[14]*5,pbmrq=[.8]+[1.2]*10))
        if method=="query_history_k_data_plus":
            return pd.DataFrame(dict(code=CODE,date=DAYS,adjustflag="3",tradestatus="1",
                                     pettm=[self.hist]*199+[8.],pbmrq=[1.1]*199+[.8]))
        if method=="query_profit_data":
            if self.missing:
                return pd.DataFrame()
            period = pd.Period(f"{kw['year']}Q{kw['quarter']}")
            return pd.DataFrame([dict(code=CODE,statdate=str(period.end_time.date()),
                pubdate=self.pub if period.year==2024 else "2024-03-01",
                netprofit=self.profit if period.year==2024 else 100)])
        return None

    def frame(self):
        return pd.DataFrame(dict(code=[c[3:] for c in self.codes],prior20=[self.lag]+[0.]*10,
                                 rebound5=[self.recovery]+[0.]*10,amount20=self.amount,close=11.,ma10=10.,bias20=1.))

    def history(self,code,days,index=False):
        if index:
            return super().history(code,days,index=True)
        c = np.full(len(days),10.)
        if code==CODE:
            c[-25:-5] = np.linspace(9.98,9.30,20)
            c[-5:] = np.linspace(9.31,9.6,5)
        return raw(c,code).assign(amount=1e8)


class Valuation(unittest.TestCase):
    def run_case(self,**kw):
        f = Vendor()
        for k,v in kw.items():
            setattr(f,k,v)
        return value.evaluate(f,f.frame(),DAYS,[]).iloc[0]

    def test_leave_one_out(self):
        r = self.run_case()
        self.assertEqual(r.peer_n,10)
        self.assertEqual(r.peer_median,12)
        self.assertAlmostEqual(r.discount,100/3)
        self.assertEqual(r.history_n,199)
        self.assertEqual(r.history_pct,0)
        self.assertAlmostEqual(r.profit_yoy,5)
        self.assertEqual(r.is_value,1)
        self.assertEqual(value.percentile(5,np.array([4,5,5,7])),50)

    def test_sector(self):
        self.assertEqual(value.basis("J66货币金融服务"),"PB")
        self.assertEqual(value.basis("C31黑色金属冶炼和压延加工业"),"PB")
        r = self.run_case(industry="银行")
        self.assertEqual(r.multiple,"PB")
        self.assertEqual(r.ratio,.8)
        self.assertEqual(r.is_value,1)
        self.assertEqual(self.run_case(pe=-2).is_value,0)

    def test_filters(self):
        for settings in [dict(profit=99),dict(lag=-1),dict(recovery=0),dict(amount=.1),
                         dict(hist=7.),dict(missing=True),dict(pe=9.),dict(pub="2025-03-31"),
                         dict(pub="2025-04-02")]:
            with self.subTest(**settings):
                self.assertEqual(self.run_case(**settings).is_value,0)
        self.assertIn("末日",self.run_case(pe=9.).value_status)
        self.assertIn("未核实",self.run_case(pub="2025-03-31").value_status)
        self.assertIn("同比下降",self.run_case(profit=90).value_status)
        with self.assertRaisesRegex(ValueError,"覆盖"):
            self.run_case(stale=15)
        with self.assertRaisesRegex(ValueError,"覆盖"):
            self.run_case(stale=-1)

    def test_industry_size(self):
        f = Vendor()
        d = f.frame().iloc[:10]
        result = value.evaluate(f,d,DAYS,[])
        self.assertTrue(result.value_status.eq("行业数据不足").all())
        self.assertFalse(result.is_value.any())

    def test_publish_both_modes(self):
        f = Vendor()
        with TemporaryDirectory() as root, patch("ashare8.__main__.universe",return_value=(dict.fromkeys(f.codes,"示例"),[])):
            for classic in [True,False]:
                folder = scan(f,root,top=1,classic=classic)
                meta = json.loads((folder/"summary.json").read_text())
                self.assertEqual(meta["counts"][value.TITLE],1)
                self.assertEqual(len(meta["counts"]),12)
                self.assertIn("净利润同比%",(folder/"report.html").read_text())
                audit = pd.read_csv(folder/"valuation.csv",dtype={"code":str})
                self.assertEqual(audit.loc[audit.is_value.eq(1),"code"].tolist(),[CODE[3:]])

    def test_unknown_is_not_zero(self):
        f = Vendor()
        f.missing = True
        notes = []
        full, picks = value.attach(f, f.frame(), DAYS, notes, 30)
        self.assertTrue(full.is_value.isna().all())
        self.assertTrue(picks.empty)
        self.assertIn("未知", notes[-1])
        f.missing = False
        f.profit = 85
        full, picks = value.attach(f, f.frame(), DAYS, [], 30)
        self.assertTrue(full.is_value.eq(0).all())
        self.assertTrue(picks.empty)

    def test_partial_unknown(self):
        f = Vendor()
        f.codes = f.codes+["sz.000011"]
        load = f.get
        def one_missing(method,*args,**kwargs):
            if method=="query_stock_industry":
                return load(method,*args,**kwargs).iloc[:-1]
            if method=="query_daily_history_k_AStock":
                q = load_quote(method,*args,**kwargs)
                return pd.concat([q,q.iloc[[-1]].assign(code=f.codes[-1])])
            return load(method,*args,**kwargs)
        load_quote = Vendor().get
        f.get = one_missing
        d = Vendor().frame()
        d = pd.concat([d,d.iloc[[-1]].assign(code="000011")],ignore_index=True)
        full, picks = value.attach(f,d,DAYS,[],30)
        self.assertEqual(len(picks),1)
        self.assertEqual(full.is_value.isna().sum(),1)
        self.assertTrue(pd.isna(full.is_value.iloc[-1]))

    def test_mixed_classifications(self):
        f = Vendor()
        load = f.get
        def mixed(method,*args,**kwargs):
            raw = load(method,*args,**kwargs)
            if method=="query_stock_industry":
                raw.loc[0,"industryclassification"] = "证监会行业分类"
            return raw
        f.get = mixed
        data = value.evaluate(f,f.frame(),DAYS,[])
        self.assertFalse(data.is_value.any())
        self.assertTrue(data.peer_n.isna().all())

    def test_original(self):
        d = bars(early())
        d.loc[len(d)-2,"high"] = d.close.iloc[-1]
        d.loc[len(d)-1,"volume"] = 200
        old = describe(d,"002832","示例",{},classic=True)
        new = describe(d,"002832","示例",{})
        self.assertEqual(old["breakout_prev_high_20"],1)
        self.assertEqual(new["breakout_prev_high_20"],0)
        self.assertAlmostEqual(old["vol_ratio_20"],200/105)
        self.assertEqual(new["vol_ratio_20"],2)
        hot = describe(bars(np.linspace(1,20,200)),"000002","示例",{},classic=True)
        _,tables = rank([old,hot],classic=True)
        self.assertEqual(tables["多头排列"].code.iloc[0],"000002")
