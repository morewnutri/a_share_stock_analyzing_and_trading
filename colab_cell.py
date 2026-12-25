#@title Cell 2 · 沪深主板十二表（原八表＋巨阳战法＋三组吸筹）
def run_stock_tables(as_of=None, top=30, chips=True, refresh=False, trace_stock=None,
                     classic=True, giant_body=5.0, giant_volume=1.5, giant_days=20):
    from pathlib import Path
    import runpy
    import subprocess
    import tempfile

    repo = "https://github.com/morewnutri/a_share_stock_analyzing_and_trading.git"
    revision = "main"
    dest = Path("ashare8_output").resolve()  # Colab 默认 /content/ashare8_output
    if not trace_stock:
        (dest / "last_run.txt").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        def git(*args):
            return subprocess.run(["git", *args], cwd=tmp, check=True,
                                  stdout=subprocess.PIPE, text=True).stdout.strip()
        git("init", "-q")
        git("fetch", "--quiet", "--depth", "1", repo, revision)
        git("checkout", "--quiet", "--detach", "FETCH_HEAD")
        print("Cell 2 版本", git("rev-parse", "--short", "HEAD"), flush=True)
        runner = runpy.run_path(str(Path(tmp) / "colab_runner.py"))
        return runner["run"](
            dest=dest, as_of=as_of, top=top, chips=chips, refresh=refresh,
            classic=classic, trace_stock=trace_stock, giant_body=giant_body,
            giant_volume=giant_volume, giant_days=giant_days,
        )


stock_report = None
stock_report = run_stock_tables(
    as_of=None,         # 最新完整交易日，历史日可填 "2026-11-25"
    top=30,             # 每张表至多显示 30 只
    chips=True,         # 仅榜单展示筹码，开关不影响排名
    refresh=False,      # 复用已核验的同日日线
    classic=True,       # 经典入选条件，表 6 强度优先
    trace_stock=None,   # 全市场；改为 ("sz.002832", "2026-03") 只查单股
    giant_body=5.0,     # 表 9 最小阳线实体涨幅，单位 %
    giant_volume=1.5,   # 最低放量倍数，相对前 5 日均量
    giant_days=20,      # 压力位取此前 N 日最高价，不含当天
)
