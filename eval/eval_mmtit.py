#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_mmtit.py — MMTIT-Bench 评测：charBLEU / charChrF（顺序不变实现）+ 可选 COMET。

charBLEU/charChrF 用字符级 n-gram 自实现（与 paper2_work 既有脚本同款，已实测正序=倒序）：
本地经验：sacrebleu tokenize="zh" 有顺序依赖 bug（同批正序 61.09 vs 倒序 9.30），一律禁用；
本实现为逐句函数 + 宏平均，按构造顺序不变（--selftest 会当场验证）。
COMET（wmt22-comet-da）可选：必须在 comet_eval 环境跑（transformers 4.57.6 + unbabel-comet 2.2.7；
qwen3vl_eval 的 transformers 5.21 与 comet 的 xlmr 不兼容）。

用法（51 机上）：
  # 主指标（任意 python 均可）
  python eval/eval_mmtit.py --pred preds/mmtit_o2z.jsonl --direction other2zh --selftest
  # 加 COMET（必须用 comet_eval 环境）
  /home/zwr/data/anaconda3/envs/comet_eval/bin/python \
      eval/eval_mmtit.py --pred preds/mmtit_o2z.jsonl --direction other2zh --comet
"""
import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit_paths import get, load_paths  # noqa: E402


def char_ngrams(s, n):
    s = re.sub(r"\s+", "", s.lower())
    return [s[i:i + n] for i in range(max(0, len(s) - n + 1))] if s else []


def char_bleu(hyp, ref, N=4):
    precs = []
    h1 = char_ngrams(hyp, 1)
    for n in range(1, N + 1):
        hn = Counter(char_ngrams(hyp, n))
        rn = Counter(char_ngrams(ref, n))
        if not hn:
            precs.append(0.0)
            continue
        hits = sum(min(c, rn.get(g, 0)) for g, c in hn.items())
        precs.append(hits / max(1, sum(hn.values())))
    geo = math.exp(sum(math.log(p) for p in precs) / N) if all(p > 0 for p in precs) else 0.0
    bp = 1.0 if len(h1) > len(char_ngrams(ref, 1)) else \
        math.exp(1 - len(char_ngrams(ref, 1)) / max(len(h1), 1))
    return 100 * bp * geo


def char_chrf(hyp, ref, beta=2.0):
    p = r = 0.0
    for n in range(1, 5):
        hn = Counter(char_ngrams(hyp, n))
        rn = Counter(char_ngrams(ref, n))
        if not hn or not rn:
            continue
        p += sum(min(c, rn.get(g, 0)) for g, c in hn.items()) / max(1, sum(hn.values()))
        r += sum(min(c, hn.get(g, 0)) for g, c in rn.items()) / max(1, sum(rn.values()))
    p /= 4
    r /= 4
    if p + r == 0:
        return 0.0
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def load_pairs(pred_path, ref_fn, id_key="image_id"):
    """pred 行 {id, pred}（infer_timt.py 输出）与 ref 按 id 对齐；id 重复取首个。"""
    preds = {}
    for line in open(pred_path, encoding="utf-8"):
        r = json.loads(line)
        iid = r.get("id") or r.get(id_key)
        if iid is not None and iid not in preds:
            preds[iid] = (r.get("pred") or "").strip()
    pairs = []
    for iid, pred in preds.items():
        ref = ref_fn(iid)
        if ref is None:
            continue
        pairs.append((iid, pred, ref))
    return pairs


def score_pairs(pairs):
    n = len(pairs)
    bs = [char_bleu(p, r) for _, p, r in pairs]
    cs = [char_chrf(p, r) for _, p, r in pairs]
    empty = sum(1 for _, p, _ in pairs if not p)
    return {
        "n": n,
        "charBLEU": sum(bs) / n if n else 0.0,
        "charChrF": sum(cs) / n if n else 0.0,
        "empty": empty,
    }


def selftest(pairs):
    """顺序不变性现场验证：洗牌后分数必须逐位相同。"""
    if not pairs:
        print("[selftest] SKIP（无样本）")
        return
    rng = random.Random(0)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    a, b = score_pairs(pairs), score_pairs(shuffled)
    same = (abs(a["charBLEU"] - b["charBLEU"]) < 1e-9 and
            abs(a["charChrF"] - b["charChrF"]) < 1e-9)
    print(f"[selftest] 正序 charBLEU={a['charBLEU']:.4f} charChrF={a['charChrF']:.4f} | "
          f"乱序 charBLEU={b['charBLEU']:.4f} charChrF={b['charChrF']:.4f} -> "
          f"{'PASS 顺序不变' if same else 'FAIL 顺序依赖!'}")
    if not same:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="paths.yaml 路径（缺省 <kit>/configs/paths.yaml）")
    ap.add_argument("--pred", required=True, help="infer_timt.py 输出的 preds jsonl")
    ap.add_argument("--annotation", default=None,
                    help="MMTIT annotation.jsonl（缺省 paths.yaml data.mmtit_annotation）")
    ap.add_argument("--direction", required=True, choices=["other2zh", "other2en"])
    ap.add_argument("--comet", action="store_true",
                    help="加算 COMET（wmt22-comet-da；必须用 comet_eval 环境的 python 跑）")
    ap.add_argument("--selftest", action="store_true", help="顺序不变性现场验证")
    args = ap.parse_args()

    cfg = load_paths(args.config)
    ann_path = args.annotation or get(cfg, "data.mmtit_annotation")
    ref_key = "translation_zh" if args.direction == "other2zh" else "translation_en"

    anns = {}
    for line in open(ann_path, encoding="utf-8"):
        a = json.loads(line)
        anns[a["image_id"]] = a
    pairs = load_pairs(args.pred, lambda iid: anns[iid].get(ref_key) if iid in anns else None)

    res = score_pairs(pairs)
    print(f"=== MMTIT-Bench {args.direction} | pred={args.pred}")
    print(f"n={res['n']}  empty={res['empty']} ({res['empty']/max(res['n'],1)*100:.1f}%)")
    print(f"charBLEU = {res['charBLEU']:.2f}")
    print(f"charChrF = {res['charChrF']:.2f}")
    if args.selftest:
        selftest(pairs)

    if args.comet:
        try:
            from comet import download_model, load_from_checkpoint  # noqa: E402
        except ImportError as e:
            print(f"[COMET] import 失败：{e}")
            print("[COMET] 请改用 comet_eval 环境的 python 重跑（transformers 4.57.6），"
                  "见 paths.yaml env.comet_python。")
            sys.exit(2)
        comet_inputs = [{"src": anns[iid]["parsing_anno"], "mt": p, "ref": r}
                        for iid, p, r in pairs]
        model_path = download_model("Unbabel/wmt22-comet-da")
        model = load_from_checkpoint(model_path)
        out = model.predict(comet_inputs, batch_size=16, gpus=0)
        print(f"COMET = {out.system_score:.4f}")


if __name__ == "__main__":
    main()
