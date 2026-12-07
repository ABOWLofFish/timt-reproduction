#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_remaining_input.py — pool 中尚未产链的行（链生成重试配方的第一步）。

用法: python data/build_remaining_input.py <pool.jsonl> <已产链.jsonl> <输出.jsonl>
"""
import json
import sys


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: build_remaining_input.py <pool.jsonl> <done.jsonl> <out.jsonl>")
    pool_path, done_path, out_path = sys.argv[1:4]
    done = set()
    for line in open(done_path, encoding="utf-8"):
        done.add(json.loads(line).get("id"))
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for line in open(pool_path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("id") not in done:
                f.write(line)
                n += 1
    print(f"remaining={n}")


if __name__ == "__main__":
    main()
