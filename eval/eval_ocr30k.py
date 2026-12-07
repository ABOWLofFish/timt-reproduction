#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_ocr30k.py — OCRMT30K（v2.0，中→英，test 3449 张）评测：
charBLEU / charChrF（顺序不变实现）+ 可选 COMET。

与 eval_mmtit.py 同一套字符级 n-gram 实现（顺序不变；sacrebleu tokenize="zh" 有顺序依赖 bug，
禁用）。参考译文用 before_tok_bpe 的干净版 ocr_en_test.txt（after_tok_bpe 的 test.tok.lower.en
是 BPE 化小写文本，含 "@@" 分隔符，勿用）。对齐 MT3 OOD 口径（其报 chrF++/METEOR，我们报
charBLEU/charChrF 自实现 + 可选 COMET）。

用法（51 机上）：
  python eval/eval_ocr30k.py --pred preds/ocr30k.jsonl --selftest
  # 加 COMET（必须用 comet_eval 环境的 python；src=ocr_zh_test.txt 各行）：
  /home/zwr/data/anaconda3/envs/comet_eval/bin/python eval/eval_ocr30k.py \
      --pred preds/ocr30k.jsonl --comet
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


def selftest(rows):
    """顺序不变性现场验证。"""
    if not rows:
        print("[selftest] SKIP（无样本）")
        return
    rng = random.Random(0)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    a_b = sum(char_bleu(r["pred"], r["ref"]) for r in rows) / len(rows)
    a_c = sum(char_chrf(r["pred"], r["ref"]) for r in rows) / len(rows)
    b_b = sum(char_bleu(r["pred"], r["ref"]) for r in shuffled) / len(shuffled)
    b_c = sum(char_chrf(r["pred"], r["ref"]) for r in shuffled) / len(shuffled)
    same = abs(a_b - b_b) < 1e-9 and abs(a_c - b_c) < 1e-9
    print(f"[selftest] 正序 charBLEU={a_b:.4f} charChrF={a_c:.4f} | "
          f"乱序 charBLEU={b_b:.4f} charChrF={b_c:.4f} -> "
          f"{'PASS 顺序不变' if same else 'FAIL 顺序依赖!'}")
    if not same:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="paths.yaml 路径（缺省 <kit>/configs/paths.yaml）")
    ap.add_argument("--pred", required=True, help="infer_timt.py --mode ocr30k 的输出")
    ap.add_argument("--img-list", default=None,
                    help="image_test.txt（缺省 paths.yaml data.ocrmt30k_image_list）")
    ap.add_argument("--refs", default=None,
                    help="参考译文文件（缺省 paths.yaml data.ocrmt30k_test_refs）")
    ap.add_argument("--srcs", default=None,
                    help="COMET 用的源文（缺省 paths.yaml data.ocrmt30k_test_srcs）")
    ap.add_argument("--comet", action="store_true",
                    help="加算 COMET（wmt22-comet-da；必须用 comet_eval 环境跑）")
    ap.add_argument("--selftest", action="store_true", help="顺序不变性现场验证")
    args = ap.parse_args()

    cfg = load_paths(args.config)
    img_list = args.img_list or get(cfg, "data.ocrmt30k_image_list")
    refs_path = args.refs or get(cfg, "data.ocrmt30k_test_refs")

    names = [l.strip() for l in open(img_list, encoding="utf-8") if l.strip()]
    refs = [l.rstrip("\n") for l in open(refs_path, encoding="utf-8")]
    if len(names) != len(refs):
        print(f"[WARN] image_test 行数 {len(names)} != refs 行数 {len(refs)}，按 min 截齐")
    ref_map = {names[i]: refs[i] for i in range(min(len(names), len(refs)))}

    src_map = {}
    if args.srcs:
        srcs_path = args.srcs or get(cfg, "data.ocrmt30k_test_srcs")
        srcs = [l.rstrip("\n") for l in open(srcs_path, encoding="utf-8")]
        src_map = {names[i]: srcs[i] for i in range(min(len(names), len(srcs)))}

    preds = {}
    for line in open(args.pred, encoding="utf-8"):
        p = json.loads(line)
        if p.get("id") in ref_map and p["id"] not in preds:
            preds[p["id"]] = (p.get("pred") or "").strip()

    rows = [{"id": iid, "pred": pred, "ref": ref_map[iid]}
            for iid, pred in preds.items()]
    n_ref = len(ref_map)
    bs = [char_bleu(r["pred"], r["ref"]) for r in rows]
    cs = [char_chrf(r["pred"], r["ref"]) for r in rows]
    empty = sum(1 for r in rows if not r["pred"])

    print(f"=== OCRMT30K v2.0 test (zh->en) | pred={args.pred}")
    print(f"n={len(rows)}（测试集 {n_ref} 张，缺预测 {n_ref - len(rows)}）")
    print(f"charBLEU = {sum(bs)/max(len(bs),1):.2f}  (empty={empty} "
          f"{empty/max(len(rows),1)*100:.1f}%)")
    print(f"charChrF = {sum(cs)/max(len(cs),1):.2f}")
    if args.selftest:
        selftest(rows)

    if args.comet:
        try:
            from comet import download_model, load_from_checkpoint  # noqa: E402
        except ImportError as e:
            print(f"[COMET] import 失败：{e}")
            print("[COMET] 请改用 comet_eval 环境的 python 重跑（见 paths.yaml env.comet_python）。")
            sys.exit(2)
        comet_inputs = [{"src": src_map.get(r["id"], ""), "mt": r["pred"], "ref": r["ref"]}
                        for r in rows]
        model_path = download_model("Unbabel/wmt22-comet-da")
        model = load_from_checkpoint(model_path)
        out = model.predict(comet_inputs, batch_size=16, gpus=0)
        print(f"COMET = {out.system_score:.4f}")


if __name__ == "__main__":
    main()
