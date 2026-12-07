#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""infer_timt.py — SFT 模型推理（MMTIT-Bench / MIT-10M test / OCRMT30K），
带 <answer> 提取与结构率统计。

来源：51 上 J2 版（infer_timt.py，2026-12-06）拷贝 + 修订：
  修订 1：路径缺省从 configs/paths.yaml 读取；
  修订 2：新增 --mode ocr30k（读 image list 推理，供 eval_ocr30k.py 使用）；
  修订 3：MIT-10M 图片解析——test jsonl 的 img 字段是相对路径（如 zh/b4/9c/zh_10844713.jpg），
          先试 <imgdir>/<相对路径>，再回退 <imgdir>/<basename>（51 上已抽取的 100 张平铺目录）；
  修订 4：输出行加 mode 字段。

提取器（spec §3.3 统一口径，跨基座同一套）：
  direct = 全输出；其余 = <answer>…</answer> 主通道 → </think> 后置回退 → 全输出兜底（记告警）。
评测口径对齐论文 §3.4："only the final translation text is evaluated, excluding
intermediate reasoning traces"。

用法:
  # MMTIT（论文 Fig-1 prompt，greedy，enable_thinking=False）
  python train/infer_timt.py --model ckpts/qwen35_cpr --variant cpr \
      --mode mmtit --direction other2zh --out preds/mmtit_o2z.jsonl --n 20
  # MIT-10M（按 src/tgt 筛选 100 条/方向）
  python train/infer_timt.py --model ckpts/qwen35_cpr --variant cpr \
      --mode mit10m --src-lang ZH --tgt-lang EN --out preds/mit_zhen.jsonl
  # OCRMT30K（中→英，3449 张）
  python train/infer_timt.py --model ckpts/qwen35_cpr --variant cpr \
      --mode ocr30k --out preds/ocr30k.jsonl
输出行: {id, pred, raw, variant, mode}；pred=计分用译文（Direct 全输出；其余取 <answer>）。
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit_paths import get, load_paths  # noqa: E402

import torch
from PIL import Image


def extract_answer(text, variant):
    if variant == "direct":
        return text.strip()
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)      # 主通道
    if m:
        return m.group(1).strip()
    m = re.search(r"</think>\s*(.*)$", text, re.S)              # 回退1：去 think 前缀
    if m:
        return m.group(1).strip()
    return text.strip()                                          # 回退2：全输出（记告警）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="paths.yaml 路径（缺省 <kit>/configs/paths.yaml）")
    ap.add_argument("--model", required=True, help="SFT 后模型目录或基座路径")
    ap.add_argument("--annotation", default=None,
                    help="mmtit/mit10m 的 annotation jsonl（缺省按 mode 取 paths.yaml）")
    ap.add_argument("--imgdir", default=None,
                    help="图片目录（mmtit 缺省 paths.yaml data.mmtit_images；mit10m 缺省 "
                         "data.mit10m_test_zh_imgs；ocr30k 缺省 data.ocrmt30k_images_dir）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["mmtit", "mit10m", "ocr30k"], required=True)
    ap.add_argument("--direction", choices=["other2zh", "other2en"], default=None)
    ap.add_argument("--src-lang", default=None)
    ap.add_argument("--tgt-lang", default=None)
    ap.add_argument("--img-list", default=None,
                    help="ocr30k 的 image list txt（缺省 paths.yaml data.ocrmt30k_image_list）")
    ap.add_argument("--prompt", default=None, help="覆盖默认 prompt（ocr30k 等）")
    ap.add_argument("--variant", choices=["direct", "simplecot", "cpr"], required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--size-longest", type=int, default=2457600,
                    help="图像预算（必须与训练一致；8×A6000 版默认 2.34M px²）")
    args = ap.parse_args()

    cfg = load_paths(args.config)
    if args.mode == "mmtit":
        if not args.direction:
            raise SystemExit("[FATAL] --mode mmtit 必须给 --direction other2zh|other2en")
        args.annotation = args.annotation or get(cfg, "data.mmtit_annotation")
        args.imgdir = args.imgdir or get(cfg, "data.mmtit_images")
        target = "chinese" if args.direction == "other2zh" else "english"
        prompt = args.prompt or f"Translate the text content in the image into {target}."
    elif args.mode == "mit10m":
        if not args.src_lang or not args.tgt_lang:
            raise SystemExit("[FATAL] --mode mit10m 必须给 --src-lang 与 --tgt-lang")
        args.annotation = args.annotation or get(cfg, "data.mit10m_test_zh_jsonl")
        args.imgdir = args.imgdir or get(cfg, "data.mit10m_test_zh_imgs")
        prompt = args.prompt or (f"Translate the text in the image from "
                                 f"{args.src_lang} into {args.tgt_lang}.")
    else:  # ocr30k
        args.img_list = args.img_list or get(cfg, "data.ocrmt30k_image_list")
        args.imgdir = args.imgdir or get(cfg, "data.ocrmt30k_images_dir")
        prompt = args.prompt or "Translate the text content in the image into english."

    from transformers import AutoProcessor, AutoModelForImageTextToText
    print(f"[load] {args.model}", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    try:
        processor.image_processor.size = {"longest_edge": args.size_longest,
                                          "shortest_edge": 65536}
        print(f"[px] longest={args.size_longest}", flush=True)
    except Exception as e:
        print("[px] set failed:", e, flush=True)
    model.eval()
    print("[load] done", flush=True)

    if args.mode == "mmtit":
        rows = [json.loads(l) for l in open(args.annotation, encoding="utf-8") if l.strip()]
        for a in rows:
            a["_id"] = a.get("image_id") or a.get("id")
            a["_img"] = os.path.join(args.imgdir, a["_id"])
    elif args.mode == "mit10m":
        rows = [json.loads(l) for l in open(args.annotation, encoding="utf-8") if l.strip()]
        rows = [r for r in rows
                if r.get("src_lang") == args.src_lang and r.get("tgt_lang") == args.tgt_lang]
        for r in rows:
            r["_id"] = r.get("id")
            rel = r.get("img", "")
            cand1 = os.path.join(args.imgdir, rel) if rel else ""
            cand2 = os.path.join(args.imgdir, os.path.basename(rel)) if rel else ""
            r["_img"] = cand1 if cand1 and os.path.exists(cand1) else cand2
    else:  # ocr30k
        rows = []
        for line in open(args.img_list, encoding="utf-8"):
            name = line.strip()
            if not name:
                continue
            rows.append({"_id": name, "_img": os.path.join(args.imgdir, name)})
    if args.n:
        rows = rows[: args.n]

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass

    stat = {"total": 0, "think_open": 0, "answer_found": 0, "empty": 0, "error": 0}
    n_new = 0
    for ann in rows:
        iid = ann["_id"]
        img_path = ann["_img"]
        if iid in done:
            stat["total"] += 1
            continue
        if not img_path or not os.path.exists(img_path):
            stat["error"] += 1
            print(f"[skip] missing {img_path}", flush=True)
            continue
        try:
            pil_img = Image.open(img_path).convert("RGB")
            messages = [{"role": "user", "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt}]}]
            try:
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except Exception:
                text = processor.apply_chat_template(messages, tokenize=False,
                                                     add_generation_prompt=True)
            inputs = processor(text=[text], images=[pil_img], return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False)
            resp = processor.decode(gen[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
            resp = re.sub(r"^<think>.*?</think>\s*", "", resp, flags=re.DOTALL).strip()
            pred = extract_answer(resp, args.variant)
            stat["total"] += 1
            if "<think>" in resp:
                stat["think_open"] += 1
            if re.search(r"<answer>", resp):
                stat["answer_found"] += 1
            if not pred:
                stat["empty"] += 1
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": iid, "pred": pred, "raw": resp,
                                    "variant": args.variant, "mode": args.mode},
                                   ensure_ascii=False) + "\n")
            n_new += 1
            if n_new % 20 == 0:
                print(f"[progress] new={n_new} total={stat['total']}", flush=True)
        except Exception as e:
            stat["error"] += 1
            print(f"[error] {iid}: {type(e).__name__}: {str(e)[:150]}", flush=True)
    n = stat["total"]
    print(f"[done] total={n} think_rate={stat['think_open']/max(n,1):.3f} "
          f"answer_rate={stat['answer_found']/max(n,1):.3f} "
          f"empty_rate={stat['empty']/max(n,1):.3f} "
          f"errors={stat['error']} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
