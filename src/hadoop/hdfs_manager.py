"""HDFS 命令封装；仅创建目录、上传新文件和只读检查，不提供删除/覆盖接口。"""

from __future__ import annotations

import subprocess
from pathlib import Path


class HDFSManager:
    def __init__(self, hdfs_cli="hdfs", uri="hdfs://ns1"):
        self.hdfs_cli = hdfs_cli
        self.uri = uri.rstrip("/")

    def _run(self, args, capture=True):
        command = [self.hdfs_cli, "dfs"] + list(args)
        return subprocess.run(command, check=True, text=True,
                              capture_output=capture, encoding="utf-8")

    def exists(self, remote_path):
        result = subprocess.run([self.hdfs_cli, "dfs", "-test", "-e", remote_path])
        if result.returncode == 0:
            return True
        if result.returncode == 1:
            return False
        raise RuntimeError("hdfs dfs -test failed for {}".format(remote_path))

    def mkdirs(self, remote_path):
        self._run(["-mkdir", "-p", remote_path])

    def upload_new(self, local_path, remote_path):
        local_path = Path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(str(local_path))
        if self.exists(remote_path):
            raise FileExistsError("refusing to overwrite HDFS path: {}".format(remote_path))
        self._run(["-put", str(local_path), remote_path])
        if not self.exists(remote_path):
            raise RuntimeError("uploaded file did not appear in HDFS: {}".format(remote_path))

    def download_new(self, remote_path, local_path):
        """下载 HDFS 文件到一个尚不存在的本地路径，避免静默覆盖。"""
        local_path = Path(local_path)
        if local_path.exists():
            raise FileExistsError("refusing to overwrite local path: {}".format(local_path))
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._run(["-get", remote_path, str(local_path)])
        if not local_path.is_file():
            raise RuntimeError("downloaded file did not appear locally: {}".format(local_path))
        return local_path

    def list(self, remote_path):
        return self._run(["-ls", "-R", remote_path]).stdout

    def read_head(self, remote_path, lines=5):
        result = subprocess.run([self.hdfs_cli, "dfs", "-cat", remote_path],
                                check=True, capture_output=True)
        return b"\n".join(result.stdout.splitlines()[:lines]).decode("utf-8")
