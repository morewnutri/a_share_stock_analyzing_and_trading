#@title Cell 2 · 主板八表（收盘快照，独立运行）
def run_stock_tables(as_of=None, top=30, chips=True, refresh=False, trace_stock=None):
    from pathlib import Path
    import subprocess, sys, tempfile
    from IPython.display import HTML, display

    repository = "https://github.com/morewnutri/a_share_stock_analyzing_and_trading.git"
    revision = "538d4aa3d872a784dfb32c859a8a14cc0f66544b"
    dest = Path("ashare8_output").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        def run(*args):
            subprocess.run(args, cwd=tmp, check=True)
        run("git", "clone", "--quiet", "--no-checkout", repository, ".")
        run("git", "checkout", "--quiet", "--detach", revision)
        run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt")
        if trace_stock:
            run(sys.executable, "-u", "-m", "ashare8.trace", *trace_stock)
            return None
        args = ["--dest", str(dest), "--top", str(top)]
        if as_of:
            args += ["--as-of", as_of]
        if refresh:
            args += ["--refresh"]
        if not chips:
            args += ["--no-chips"]
        run(sys.executable, "-u", "-m", "ashare8", *args)
    folder = dest / (dest/"last_run.txt").read_text().strip()
    display(HTML((folder/"report.html").read_text(encoding="utf-8")))
    return folder

# 修改此处。as_of 可填历史日期。仅查单股可填 trace_stock=("sz.002832", "2026-03")。
stock_report = None
stock_report = run_stock_tables(as_of=None, top=30, chips=True, refresh=False, trace_stock=None)
