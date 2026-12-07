#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_retry_input.py — 从 gen_cpr_chain.py 的 .dropped 文件反查 pool，生成补产输入。

用法: python data/build_retry_input.py <pool.jsonl> <out.jsonl.dropped> <补产输入.jsonl>
"""
import json
import sys


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: build_retry_input.py <pool.jsonl> <dropped.txt> <out.jsonl>")
    pool_path, dropped_path, out_path = sys.argv[1:4]
    ids = set()
    for line in open(dropped_path, encoding="utf-8"):
        ids.add(line.split("\t")[0])
    sel = []
    for line in open(pool_path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("id") in ids:
            sel.append(r)
    missing = ids - {r.get("id") for r in sel}
    with open(out_path, "w", encoding="utf-8") as f:
        for r in sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"retry_input={len(sel)} missing_ids={len(missing)}")


if __name__ == "__main__":
    main()
