#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mt3_subset_2k.py — 从 15K pool 抽 2K 子集（仅用于 MT3 式 RL 的冒烟/小规模调试）。

正式训练（train/grpo_mt3_rule.py 默认）用**全量 15K**（--data 可多文件=双语 30K），
本脚本保留给 8–16 步冒烟与预算受限的小规模对照（计划 §5.1 的共享机成本压缩档）。
口径：easy/medium/hard = 600/600/800（30/30/40），seed 42；与 sample_trans_data.py 同一套
rng 纪律（rng=random.Random(42)，逐难度桶 rng.sample → 拼入 → rng.shuffle → 截断）。
MT3 官方 15K 选取未披露（plan §2/§5）——子集自选、seed 42、同分层，论文脚注声明。

用法（51 机上）：
  python data/mt3_subset_2k.py \
      --pool-key data.trans_zhen_15k \
      --out /mnt/sdb/zwr/Image2Text/paper2_work/data/mt3_rl_zhen_2k.jsonl
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit_paths import get, load_paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="paths.yaml 路径（缺省 <kit>/configs/paths.yaml）")
    ap.add_argument("--pool", default=None, help="15K pool jsonl（缺省取 --pool-key）")
    ap.add_argument("--pool-key", default="data.trans_zhen_15k",
                    help="paths.yaml 中指向 15K pool 的键")
    ap.add_argument("--out", required=True)
    ap.add_argument("--easy", type=int, default=600)
    ap.add_argument("--medium", type=int, default=600)
    ap.add_argument("--hard", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_paths(args.config)
    pool = args.pool or get(cfg, args.pool_key)
    if not pool:
        raise SystemExit(f"[FATAL] --pool 未给且 paths.yaml 无键 {args.pool_key}")

    rows = [json.loads(l) for l in open(pool, encoding="utf-8")]
    by_diff = {1: [], 2: [], 3: []}
    for r in rows:
        d = r.get("difficulty", 2)
        if d not in by_diff:
            d = 2
        by_diff[d].append(r)
    print(f"[pool] n={len(rows)} easy={len(by_diff[1])} medium={len(by_diff[2])} "
          f"hard={len(by_diff[3])}", flush=True)

    rng = random.Random(args.seed)
    sub = []
    for d, n in [(1, args.easy), (2, args.medium), (3, args.hard)]:
        if n > len(by_diff[d]):
            raise SystemExit(f"[FATAL] 难度 {d} 配额 {n} 超过桶容量 {len(by_diff[d])}")
        sub.extend(rng.sample(by_diff[d], n))
    rng.shuffle(sub)
    sub = sub[: args.easy + args.medium + args.hard]

    ddist = {d: sum(1 for r in sub if r.get("difficulty") == d) for d in (1, 2, 3)}
    assert ddist == {1: args.easy, 2: args.medium, 3: args.hard}, ddist
    print(f"[sample] n={len(sub)} difficulty_dist={ddist}", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in sub:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[out] saved {args.out}", flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
