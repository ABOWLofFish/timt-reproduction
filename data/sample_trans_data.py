#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sample_trans_data.py — 从原始 MIT-10M jsonl 复现 15K 训练子集（与 51 上 J0 已建的两份逐位一致）。

采样逻辑逐行对齐 51 上已建子集的构建脚本（build_mit10m_subset.py / build_enzh_15k.py）：
  1. 逐行读原始 jsonl；--filter-split 非空时只留 split==该值 的行
     （EN-ZH 传 --filter-split train；ZH-EN 原始脚本未过滤——该文件全为 train，勿加过滤）；
  2. 按 difficulty∈{1,2,3} 分桶（缺失默认 2）；
  3. rng = random.Random(42)：逐桶 rng.sample(桶, 配额)（easy 4500 / medium 4500 / hard 6000），
     按 easy→medium→hard 顺序拼入 sub；
  4. rng.shuffle(sub) 后取前 15000 行——输出顺序 = shuffle 后顺序（id 清单即按此顺序导出）；
  5. 写出的行与原始行完全相同（字段 id/img/box_cnt/difficulty/cate_id/cate_name/split/
     src_lang/tgt_lang/src_text/tgt_text/src_token_len/tgt_token_len 原样保留）。

自检（--check-ids）：与 data/trans_*_15k_ids.txt 逐位比对（含顺序），不一致退出码 1。
2026-12-07 已在 51 上用 python 3.10.12 实测：两份子集的 id 与已建文件逐位一致（含顺序）。
注意：random.sample 结果依赖 Python 实现；换解释器若自检失败，请用建库同版
（51 系统 python3 = 3.10.12）复跑，或直接以已导出的 id 清单为准。

用法（51 机上，路径取自 configs/paths.yaml）：
  python data/sample_trans_data.py \
      --jsonl-key data.mit10m_raw_zh_en \
      --check-ids data/trans_zhen_15k_ids.txt \
      --out /mnt/sdb/zwr/Image2Text/paper2_work/data/mit10m_zhen_15k_repro.jsonl
  python data/sample_trans_data.py \
      --jsonl-key data.mit10m_raw_en_zh --filter-split train \
      --check-ids data/trans_enzh_15k_ids.txt \
      --out /mnt/sdb/zwr/Image2Text/paper2_work/data/mit10m_enzh_15k_repro.jsonl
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
    ap.add_argument("--jsonl", default=None,
                    help="原始 MIT-10M jsonl（缺省取 --jsonl-key 的配置值）")
    ap.add_argument("--jsonl-key", default="data.mit10m_raw_zh_en",
                    help="paths.yaml 中指向原始 jsonl 的键")
    ap.add_argument("--out", default=None, help="输出 jsonl；缺省只做自检不落盘")
    ap.add_argument("--filter-split", default=None,
                    help="只留 split==该值的行（EN-ZH 传 train；ZH-EN 不传）")
    ap.add_argument("--easy", type=int, default=4500)
    ap.add_argument("--medium", type=int, default=4500)
    ap.add_argument("--hard", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check-ids", default=None,
                    help="id 清单 txt（data/trans_*_15k_ids.txt）；给出则逐位自检断言")
    ap.add_argument("--img-check", type=int, default=500,
                    help="前 N 行图片路径存在性抽检（0 关闭；沿用 J0 的 500 抽检）")
    args = ap.parse_args()

    cfg = load_paths(args.config)
    src = args.jsonl or get(cfg, args.jsonl_key)
    if not src:
        raise SystemExit(f"[FATAL] --jsonl 未给且 paths.yaml 无键 {args.jsonl_key}")
    print(f"[load] jsonl={src} filter_split={args.filter_split}", flush=True)

    rows = []
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        if args.filter_split and r.get("split") != args.filter_split:
            continue
        rows.append(r)
    print(f"[raw] total={len(rows)}", flush=True)

    by_diff = {1: [], 2: [], 3: []}
    for r in rows:
        d = r.get("difficulty", 2)
        if d not in by_diff:
            d = 2
        by_diff[d].append(r)
    print(f"[buckets] easy={len(by_diff[1])} medium={len(by_diff[2])} "
          f"hard={len(by_diff[3])}", flush=True)

    rng = random.Random(args.seed)
    sub = []
    for d, n in [(1, args.easy), (2, args.medium), (3, args.hard)]:
        if n > len(by_diff[d]):
            raise SystemExit(
                f"[FATAL] 难度 {d} 配额 {n} 超过桶容量 {len(by_diff[d])}")
        sub.extend(rng.sample(by_diff[d], n))
    rng.shuffle(sub)
    sub = sub[: args.easy + args.medium + args.hard]
    ids = [r["id"] for r in sub]
    ddist = {d: sum(1 for r in sub if r.get("difficulty") == d) for d in (1, 2, 3)}
    print(f"[sample] n={len(sub)} difficulty_dist={ddist}", flush=True)

    if args.img_check > 0:
        n_check = min(args.img_check, len(sub))
        miss = sum(1 for r in sub[:n_check] if not os.path.exists(r.get("img", "")))
        print(f"[img-check] missing={miss}/{n_check}", flush=True)
        if miss:
            print("[WARN] 存在无效图片路径（可能是本机未挂载对应目录）", flush=True)

    if args.check_ids:
        want = [l.strip() for l in open(args.check_ids, encoding="utf-8") if l.strip()]
        if ids == want:
            print(f"[check-ids] PASS：与 {args.check_ids} 逐位一致（含顺序，{len(ids)} 个 id）",
                  flush=True)
        else:
            if len(ids) != len(want):
                print(f"[FAIL] 数量不一致：计算 {len(ids)} vs 清单 {len(want)}", flush=True)
            for i, (a, b) in enumerate(zip(ids, want)):
                if a != b:
                    print(f"[FAIL] 第 {i} 个 id 不一致：计算={a} vs 清单={b}", flush=True)
                    break
            print("[FAIL] 自检未通过。可能原因：①Python 版本不同导致 random.sample 行为差异"
                  "（请在 51 用 python 3.10.12 复跑）；②--filter-split 参数错误"
                  "（EN-ZH 必须 --filter-split train，ZH-EN 不得过滤）；③原始 jsonl 与建库时不同。",
                  flush=True)
            sys.exit(1)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in sub:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[out] saved {args.out}", flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
