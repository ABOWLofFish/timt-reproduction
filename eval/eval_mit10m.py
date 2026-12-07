#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_mit10m.py — MIT-10M test 评测：charBLEU / charChrF（顺序不变实现，含难度分层）+ 可选 COMET。

与 eval_mmtit.py 同一套 charBLEU/charChrF 实现（字符级 n-gram 自实现，顺序不变；
sacrebleu tokenize="zh" 有顺序依赖 bug，禁用）。口径对齐 MT3：每方向筛 100 条（每图一个目标语），
ZH-EN 用 test/{ZH}.jsonl 的 tgt_lang=EN 行；EN-ZH 用 test/EN.jsonl 的 tgt_lang=ZH 行（需先下 EN 测试图，
见 README 已知风险 R1）。另报 easy/medium/hard 三层分解。

用法（51 机上）：
  python eval/eval_mit10m.py --pred preds/mit_zhen.jsonl --src-lang ZH --tgt-lang EN --selftest
  # 加 COMET（必须用 comet_eval 环境的 python）：
  /home/zwr/data/anaconda3/envs/comet_eval/bin/python \
      eval/eval_mit10m.py --pred preds/mit_zhen.jsonl --src-lang ZH --tgt-lang EN --comet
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


def score_rows(rows):
    n = len(rows)
    bs = [char_bleu(r["pred"], r["ref"]) for r in rows]
    cs = [char_chrf(r["pred"], r["ref"]) for r in rows]
    return {
        "n": n,
        "charBLEU": sum(bs) / n if n else 0.0,
        "charChrF": sum(cs) / n if n else 0.0,
        "empty": sum(1 for r in rows if not r["pred"]),
    }


def selftest(rows):
    """顺序不变性现场验证。"""
    if not rows:
        print("[selftest] SKIP（无样本）")
        return
    rng = random.Random(0)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    a, b = score_rows(rows), score_rows(shuffled)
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
    ap.add_argument("--test-jsonl", default=None,
                    help="MIT-10M test jsonl（缺省 paths.yaml data.mit10m_test_zh_jsonl）")
    ap.add_argument("--src-lang", default="ZH")
    ap.add_argument("--tgt-lang", default="EN")
    ap.add_argument("--comet", action="store_true",
                    help="加算 COMET（wmt22-comet-da；必须用 comet_eval 环境跑）")
    ap.add_argument("--selftest", action="store_true", help="顺序不变性现场验证")
    args = ap.parse_args()

    cfg = load_paths(args.config)
    test_path = args.test_jsonl or get(cfg, "data.mit10m_test_zh_jsonl")

    refs = {}
    for line in open(test_path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("src_lang") == args.src_lang and r.get("tgt_lang") == args.tgt_lang:
            refs[r["id"]] = r

    preds = {}
    for line in open(args.pred, encoding="utf-8"):
        p = json.loads(line)
        if p.get("id") in refs and p["id"] not in preds:
            preds[p["id"]] = (p.get("pred") or "").strip()

    rows = [{"id": iid, "pred": pred, "ref": refs[iid]["tgt_text"],
             "difficulty": refs[iid].get("difficulty")}
            for iid, pred in preds.items()]
    missing = len(refs) - len(rows)

    print(f"=== MIT-10M test {args.src_lang}->{args.tgt_lang} | pred={args.pred}")
    print(f"n={len(rows)}（测试集 {len(refs)} 条，缺预测 {missing}）")
    res = score_rows(rows)
    print(f"charBLEU = {res['charBLEU']:.2f}  (empty={res['empty']} "
          f"{res['empty']/max(res['n'],1)*100:.1f}%)")
    print(f"charChrF = {res['charChrF']:.2f}")

    # 难度分层（MIT-10M easy/medium/hard = 30/30/40）
    for d in (1, 2, 3):
        dname = {1: "easy", 2: "medium", 3: "hard"}[d]
        drows = [r for r in rows if r["difficulty"] == d]
        if drows:
            s = score_rows(drows)
            print(f"  [{dname}] n={s['n']} charBLEU={s['charBLEU']:.2f} "
                  f"charChrF={s['charChrF']:.2f} empty={s['empty']}")
    if args.selftest:
        selftest(rows)

    if args.comet:
        try:
            from comet import download_model, load_from_checkpoint  # noqa: E402
        except ImportError as e:
            print(f"[COMET] import 失败：{e}")
            print("[COMET] 请改用 comet_eval 环境的 python 重跑（见 paths.yaml env.comet_python）。")
            sys.exit(2)
        comet_inputs = [{"src": refs[r["id"]]["src_text"], "mt": r["pred"],
                         "ref": r["ref"]} for r in rows]
        model_path = download_model("Unbabel/wmt22-comet-da")
        model = load_from_checkpoint(model_path)
        out = model.predict(comet_inputs, batch_size=16, gpus=0)
        print(f"COMET = {out.system_score:.4f}")


if __name__ == "__main__":
    main()
