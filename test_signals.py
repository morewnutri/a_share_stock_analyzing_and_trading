"""Offline checks for the four independent daily screens and Colab output."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from ashare8 import signals
from ashare8.__main__ import scan
from ashare8.screen import NAMES
from colab_runner import present
from test_screen import Offline, DAYS, raw


def giant_day(code="sz.000001"):
    d = raw(np.r_[np.linspace(8, 12, 195), 11.9, 11.8, 11.7, 11.6, 13.], code)
    d.loc[199, ["open", "low", "volume"]] = [11.9, 11.5, 150.]
    return d


def pullback(code="sz.000002"):
    return raw(np.r_[np.linspace(8, 12, 199), 10.9], code)


def green_day(code="sz.000003"):
    return raw(np.r_[np.linspace(8, 12, 197), 10., 9.8, 11.9], code)


class DailyTests(unittest.TestCase):
    def test_giant_needs_all_conditions_today(self):
        d = giant_day()
        info = signals.describe(d)
        self.assertEqual(info["is_giant"], 1)
        self.assertEqual(info["volume_multiple"], 1.5)
        self.assertLess(info["prev_rsi6"], info["prev_rsi12"])
        self.assertGreater(info["rsi6"], info["rsi12"])
        for i, col, v in [(199, "volume", 149.), (199, "open", 12.9), (179, "high", 13.)]:
            bad = d.copy()
            bad.loc[i, col] = v
            self.assertEqual(signals.describe(bad)["is_giant"], 0)
        rising = raw(np.r_[np.linspace(8, 12, 199), 13.])
        rising.loc[199, ["open", "low", "volume"]] = [12., 11.99, 200.]
        self.assertEqual(signals.describe(rising)["fail_giant_reason"], "RSI6未上穿RSI12")
        self.assertEqual(signals.describe(d, signals.Giant(volume_multiple=2))["is_giant"], 0)
        d.loc[178, "high"] = 14.
        self.assertEqual(signals.describe(d)["is_giant"], 1)
        self.assertEqual(signals.describe(d, signals.Giant(resistance_days=21))["is_giant"], 0)
        with self.assertRaises(ValueError):
            signals.Giant(body_pct=float("nan"))

    def test_run_start_is_locked(self):
        d = green_day()
        info = signals.describe(d)
        self.assertEqual(info["xc_red_days"], 2)
        self.assertEqual(info["xc_start"], DAYS[197].date().isoformat())
        self.assertGreater(info["bias12"], -5)
        self.assertEqual(info["is_oversold"], 1)
        self.assertEqual(signals.describe(d.iloc[:-1])["xc_first_red"], 0)
        self.assertEqual(signals.describe(d.iloc[:-1])["is_oversold"], 0)
        # Same two-day red run, but only its second day is deeply oversold.
        d.loc[197, ["open", "high", "low", "close"]] = [11.5, 11.51, 10., 11.5]
        info = signals.describe(d)
        self.assertEqual(info["xc_red_days"], 2)
        self.assertGreater(info["xc_bias12"], -5)
        self.assertEqual(info["is_oversold"], 0)
        second_green = raw(np.r_[np.linspace(8, 12, 196), 10., 9.8, 11.9, 11.8])
        self.assertEqual(signals.describe(second_green)["is_oversold"], 0)

    def test_first_red_and_atr(self):
        d = pullback()
        info = signals.describe(d)
        self.assertEqual(info["is_strong_rebound"], 1)
        self.assertEqual(info["is_trend_pullback"], 1)
        self.assertAlmostEqual(info["atr14"], (13*(4/198+.01)+1.11)/14)
        d["high"] += 2
        self.assertEqual(signals.describe(d)["is_trend_pullback"], 0)
        flat = signals.describe(raw(np.full(200, 10.)).assign(high=10., low=10.))
        self.assertFalse(any(flat["is_"+flag] for flag in signals.FLAGS))

    def test_html_log_csv_and_rank_in_both_modes(self):
        class Fixtures(Offline):
            def history(self, code, days, index=False):
                if index:
                    return super().history(code, days, True)
                return makers[code](code)
        makers = dict(zip(["sz.000001", "sz.000002", "sz.000003", "sz.000004"],
                          [giant_day, pullback, green_day, giant_day]))
        for classic in (False, True):
            with tempfile.TemporaryDirectory() as dest, redirect_stdout(StringIO()) as log, \
                    patch("ashare8.__main__.universe", return_value=(dict.fromkeys(makers, "例子"), [])):
                folder = scan(Fixtures(), dest, classic=classic, chips=False, top=1,
                              giant=signals.Giant(volume_multiple=1.4))
                sections = []
                present(folder, sections.append, str)
                self.assertEqual(len(sections), 12)
                self.assertIn("1.4 倍", sections[8])
                meta = json.loads((folder/"summary.json").read_text())
                self.assertEqual(list(meta["counts"]), list(NAMES))
                self.assertIsNone(meta["counts"][NAMES[7]])
                for i, name in enumerate(NAMES, 1):
                    self.assertIn(f"表{i} {name} · 选股条件", log.getvalue())
                    self.assertIn(name, sections[i-1])
                for i, expected in enumerate(["000001", "000003", "000002", "000002"], 9):
                    table = pd.read_csv(folder/f"{i:02}_{NAMES[i-1]}.csv", dtype={"code":str})
                    self.assertEqual(table.code.tolist(), [expected])

    def test_notebook_entrypoints(self):
        root = Path(__file__).parent
        entry = (root/"colab_cell.py").read_text(encoding="utf-8")
        for name in ("Cell2.ipynb", "Cell1_Cell2.ipynb"):
            nb = json.loads((root/name).read_text(encoding="utf-8"))
            sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertIn(entry, sources)
            for source in sources:
                compile(source, name, "exec")
