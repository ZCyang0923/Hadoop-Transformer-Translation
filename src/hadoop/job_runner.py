"""安全调用 Hadoop Streaming 脚本并记录墙钟耗时。"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path


def run_streaming(project_root, input_path=None, env=None):
    project_root = Path(project_root)
    script = project_root / "scripts/run_mapreduce.sh"
    if not script.is_file():
        raise FileNotFoundError(str(script))
    command = ["bash", str(script)]
    if input_path:
        command.append(input_path)
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=str(project_root), env=env,
                               text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8")
    elapsed = time.perf_counter() - started
    if completed.returncode:
        raise RuntimeError("Streaming job failed ({}):\n{}".format(
            completed.returncode, completed.stdout))
    return {"elapsed_seconds": round(elapsed, 2), "output": completed.stdout}
