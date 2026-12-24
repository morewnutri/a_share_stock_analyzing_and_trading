"""Run the scanner outside the Colab kernel, keeping its messages visible."""
from collections import deque
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TABLE_COUNT = 12
REPO = Path(__file__).resolve().parent


def run_stream(cmd, log_path, stage, env):
    print(stage, flush=True)
    lines = deque(maxlen=22)
    with log_path.open("a",encoding="utf-8") as log:
        print(stage, file=log, flush=True)
        with subprocess.Popen([str(x) for x in cmd],cwd=REPO,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    print(line,end="",flush=True)
                    log.write(line)
                    log.flush()
                    lines.append(line)
            except BaseException:
                proc.kill()
                raise
            rc = proc.wait()
    if rc:
        detail = "".join(lines).strip()[-3200:] or "子进程没有返回错误文本"
        raise RuntimeError(f"{stage}失败，退出码 {rc}。本次结果不可用。\n{detail}\n日志 {log_path}")


def environment(dest, log, env):
    requirements = REPO/"requirements.txt"
    key = hashlib.sha256(requirements.read_bytes()+sys.version.encode()).hexdigest()[:12]
    folder = dest/(".venv-"+key)
    py = folder/"bin/python"
    ready = folder/".ready"
    if not py.is_file() or not ready.is_file():
        run_stream([sys.executable,"-m","venv","--without-pip",folder],log,"创建 Cell 2 独立环境",env)
        pip = [sys.executable,"-m","pip","--python",py]
        run_stream([*pip,"install","-q","--timeout","45","-r",requirements],log,"安装十二表依赖",env)
        run_stream([*pip,"check"],log,"检查依赖",env)
        ready.touch()
    return py


def market_note(day, source=Path("/content/a_share_risk_v22/output/cell1.json")):
    if not source.is_file():
        return "没有可核对的 Cell 1，十二表独立展示。"
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        r = data["market"]
        prior = r["expected_completed_session"]
        if r["market_regime"] == "DATA_FREEZE":
            return "Cell 1 已冻结，不能将本次十二表与市场判断合用。"
        if r.get("valid_until") and datetime.fromisoformat(r["valid_until"]).timestamp() < datetime.now().timestamp():
            return "Cell 1 分钟快照已过期，十二表仅供独立查看。"
        if prior != day or data.get("board_date") != day:
            return f"时点或覆盖不一致。市场收盘日 {prior}，板块 {data.get('board_date')}，十二表 {day}。请分开解读。"
        return f"Cell 1 日线及板块与十二表收盘日同为 {day}。未用市场结论过滤个股。"
    except (AttributeError, KeyError, ValueError, OSError, TypeError):
        return "未能核对 Cell 1 的日期，仅展示独立十二表。"


def present(folder, display, HTML):
    summary = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    doc = (folder/"report.html").read_text(encoding="utf-8")
    parts = doc.split("<h3>")
    header, style_end, _ = doc.partition("</style>")
    if (len(parts) != TABLE_COUNT+1 or len(summary["counts"]) != TABLE_COUNT or not style_end or
            folder.parent.name != summary["day"] or not doc.endswith("</div>")):
        raise RuntimeError(f"报告章节或日期不完整，请检查 {folder}")
    print(f"\n本轮收盘日 {summary['day']} · 通过 {summary['valid']} · 行情异常 {summary['failures']}",flush=True)
    print(market_note(summary["day"]),flush=True)
    for note in summary["notes"]:
        print(note,flush=True)
    print("十二表展示行数", "　".join(f"{k} {v if v is not None else '未核实'}" for k,v in summary["counts"].items()),flush=True)
    print("完整报告",folder/"report.html",flush=True)
    for i, block in enumerate(parts[1:],1):
        prefix = parts[0] if i==1 else header+style_end+'<div class="a8">'
        suffix = "" if i == TABLE_COUNT else "</div>"
        try:
            display(HTML(prefix+"<h3>"+block+suffix))
        except Exception as exc:
            print(f"表 {i} 页面显示失败，完整 HTML 和 CSV 仍可查看。{exc}",flush=True)


def run(dest,as_of=None,top=30,chips=True,refresh=False,trace_stock=None, classic=True,
        giant_body=5., giant_volume=1.5, giant_days=20):
    from IPython.display import HTML, display
    dest = Path(dest).resolve()
    dest.mkdir(exist_ok=True,parents=True)
    if not trace_stock:
        (dest/"last_run.txt").unlink(missing_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="job-",dir=dest))
    log = batch/"run.log"
    print("本轮日志",log,flush=True)
    env = os.environ.copy()
    for k in ("PYTHONPATH","PYTHONHOME"):
        env.pop(k,None)
    env.update(PYTHONNOUSERSITE="1",PYTHONIOENCODING="utf-8")
    py = environment(dest,log,env)
    if trace_stock:
        run_stream([py,"-u","-m","ashare8.trace",*trace_stock],log,"单股逐日核对",env)
        return None
    receipt = batch/"complete.txt"
    cmd = [py,"-u","-m","ashare8","--dest",dest,"--top",top,"--receipt",receipt,
           "--giant-body",giant_body,"--giant-volume",giant_volume,"--giant-days",giant_days]
    if as_of:
        cmd += ["--as-of",as_of]
    if refresh:
        cmd += ["--refresh"]
    if not classic:
        cmd += ['--early']
    if not chips:
        cmd += ["--no-chips"]
    run_stream(cmd,log,"运行十二表",env)
    if not receipt.is_file():
        raise RuntimeError(f"本次没有生成完成标记，请检查 {log}")
    folder = dest/receipt.read_text(encoding="utf-8").strip()
    present(folder,display,HTML)
    return folder
