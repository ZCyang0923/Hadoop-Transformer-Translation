#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Hadoop Streaming reducer：按指标汇总数量、均值、最小/最大值和区间频数。"""

from __future__ import print_function

import json
import sys


def output(key, value):
    sys.stdout.write("%s\t%s\n" % (key, json.dumps(value, ensure_ascii=True, sort_keys=True)))


def summarize(count, total, minimum, maximum):
    return {"count": count, "avg": (float(total) / count if count else 0),
            "min": minimum, "max": maximum}


def main():
    current = None
    count = total = 0
    minimum = maximum = None
    bins = {}
    pair_count = 0
    for line in sys.stdin:
        line = line.rstrip("\r\n")
        if "\t" not in line:
            continue
        key, raw = line.split("\t", 1)
        if current is not None and key != current:
            if current in ("en_length", "zh_length", "length_ratio"):
                output(current + "_stats", summarize(count, total, minimum, maximum))
            elif current == "pair_count":
                pair_count = total
                output("pair_count", pair_count)
            elif current.startswith("en_bin_") or current.startswith("zh_bin_"):
                bins[current] = total
            current = None
            count = total = 0
            minimum = maximum = None
        if current is None:
            current = key
        try:
            value = float(raw) if key == "length_ratio" else int(raw)
        except ValueError:
            continue
        count += 1
        total += value
        minimum = value if minimum is None or value < minimum else minimum
        maximum = value if maximum is None or value > maximum else maximum
    if current is not None:
        if current in ("en_length", "zh_length", "length_ratio"):
            output(current + "_stats", summarize(count, total, minimum, maximum))
        elif current == "pair_count":
            pair_count = total
            output("pair_count", pair_count)
        elif current.startswith("en_bin_") or current.startswith("zh_bin_"):
            bins[current] = total
    output("length_distribution", bins)


if __name__ == "__main__":
    main()
