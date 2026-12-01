#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Hadoop Streaming mapper：为每个 JSONL 中英句对生成可汇总的长度指标。

兼容 Hadoop 节点上的 Python 2.7.5 和本地 Python 3；只使用标准库。
"""

from __future__ import print_function

import json
import sys


def emit(key, value):
    sys.stdout.write("%s\t%s\n" % (key, value))


def length_bin(length):
    lower = (length // 10) * 10
    return "%d-%d" % (lower, lower + 9)


def main():
    for line_number, line in enumerate(sys.stdin, 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            en, zh = row["en"], row["zh"]
            if not isinstance(en, type(u"")) or not isinstance(zh, type(u"")):
                raise ValueError("en/zh must be strings")
            en_len, zh_len = len(en), len(zh)
        except Exception as exc:
            sys.stderr.write("skip malformed input line %d: %s\n" % (line_number, exc))
            continue
        if not en_len or not zh_len:
            continue
        emit("pair_count", 1)
        emit("en_length", en_len)
        emit("zh_length", zh_len)
        emit("length_ratio", "%.8f" % (float(en_len) / zh_len))
        emit("en_bin_" + length_bin(en_len), 1)
        emit("zh_bin_" + length_bin(zh_len), 1)


if __name__ == "__main__":
    main()
