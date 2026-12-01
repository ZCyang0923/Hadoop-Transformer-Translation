"""通过 beeline 运行 Hive SQL；不启动或重配 Hive 服务。"""

from __future__ import annotations

import subprocess
from pathlib import Path


class HiveManager:
    def __init__(self, host="hadoop104", port=10000, username="jax", beeline="beeline"):
        self.url = "jdbc:hive2://{}:{}".format(host, port)
        self.username = username
        self.beeline = beeline

    def run_file(self, sql_path):
        sql_path = Path(sql_path)
        if not sql_path.is_file():
            raise FileNotFoundError(str(sql_path))
        return subprocess.run([self.beeline, "-u", self.url, "-n", self.username,
                               "--silent=true", "-f", str(sql_path)],
                              check=True, text=True, capture_output=True,
                              encoding="utf-8")

    def query(self, sql):
        return subprocess.run([self.beeline, "-u", self.url, "-n", self.username,
                               "--silent=true", "-e", sql],
                              check=True, text=True, capture_output=True,
                              encoding="utf-8")
