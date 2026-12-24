from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import numpy as np
import pandas as pd

from ashare8.data import Feed, validate
from ashare8.screen import rank, describe
from ashare8.__main__ import main
from test_screen import Offline, CODE, DAYS, early, raw
from colab_runner import market_note, present, run_stream


class ColabTests(unittest.TestCase):
    def test_nonzero_child_includes_original_error(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as output:
            log=Path(tmp)/"run.log"
            with self.assertRaisesRegex(RuntimeError,"specific reason"):
                run_stream([sys.executable,"-u","-c","print('phase');raise ValueError('specific reason')"],log,"扫描",os.environ.copy())
            self.assertIn("ValueError: specific reason",log.read_text())
            self.assertIn("phase",output.getvalue())

    def test_sdk_string_payload(self):
        d=raw(early()).astype(str)
        data=validate(d,CODE,DAYS)
        self.assertTrue(np.issubdtype(data.close.dtype,np.floating))
        for field in ["isST","tradestatus"]:
            with self.assertRaisesRegex(ValueError,"状态缺失"):
                validate(d.assign(**{field:""}),CODE,DAYS)

    def test_all_flat(self):
        d=raw(np.ones(200)*10).assign(low=10,high=10)
        _, tables = rank([describe(validate(d,CODE,DAYS),CODE[3:],"示例",{})])
        self.assertEqual(len(tables),11)
        self.assertTrue(tables["多头排列"].empty)

    def test_cross_dates(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"cell1.json"
            p.write_text(json.dumps({"market":{"market_regime":"X","expected_completed_session":"2025-02-18"},"board_date":"2025-02-18"}))
            self.assertIn("请分开解读",market_note("2025-02-17",p))
            self.assertIn("收盘日同为",market_note("2025-02-18",p))

    def test_receipt_display_and_failed_rerun(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
             patch("ashare8.__main__.universe",return_value=({CODE:"示例"},[])), \
             patch.object(Offline,"login",create=True), patch.object(Offline,"logout",create=True), \
             patch("ashare8.__main__.Feed",return_value=Offline()), \
             patch.dict("sys.modules",{"baostock":object()}):
            p=Path(tmp)
            receipt=p/"complete.txt"
            with patch.object(sys,"argv",["ashare8","--dest",tmp,"--receipt",str(receipt)]):
                main()
            folder=p/receipt.read_text()
            seen=[]
            present(folder,seen.append,str)
            self.assertEqual(len(seen),12)
            self.assertTrue(all(x.count("<h3>")==1 and "<style>" in x for x in seen))
            with patch.object(sys,"argv",["ashare8","--dest",tmp]), \
                 patch.object(Offline,"sessions",side_effect=ConnectionError("offline")):
                with self.assertRaises(ConnectionError):
                    main()
            self.assertFalse((p/"last_run.txt").exists())
            self.assertTrue((folder/"report.html").is_file())

    def test_retry_login(self):
        from unittest.mock import Mock
        sdk = Mock()
        sdk.login.side_effect=[ConnectionError("transient"), Mock(error_code="0")]
        with patch("ashare8.data.clock.sleep"):
            Feed(sdk).login()
        self.assertEqual(sdk.login.call_count,2)
