#@title Cell 2 · 原七表与低估修复观察（收盘快照）
def run_stock_tables(as_of=None, top=30, chips=True, refresh=False, trace_stock=None, classic=True):
    from pathlib import Path
    import runpy, subprocess, tempfile
    repo = "https://github.com/morewnutri/a_share_stock_analyzing_and_trading.git"
    dest = Path("ashare8_output").resolve()
    if not trace_stock:
        (dest/"last_run.txt").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        git = subprocess.run(["git","clone","--depth","1","--branch","main",repo,tmp],
                             capture_output=True, text=True)
        if git.returncode:
            raise RuntimeError("下载八表代码失败\n"+git.stderr)
        version = subprocess.check_output(["git","rev-parse","--short","HEAD"],cwd=tmp,text=True)
        print("Cell 2 版本", version.strip(),flush=True)
        runner = runpy.run_path(str(Path(tmp)/"colab_runner.py"))
        return runner["run"](dest,as_of,top,chips,refresh,trace_stock,classic)

# as_of 可填历史日期。只查单股时可填 trace_stock=("sz.002832", "2026-03")。
stock_report = None
stock_report = run_stock_tables(as_of=None, top=30, chips=True, refresh=False, trace_stock=None, classic=True)
