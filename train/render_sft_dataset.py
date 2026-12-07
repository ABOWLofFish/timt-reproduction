#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""render_sft_dataset.py — canonical 链数据 → 每基座官方聊天模板渲染 → SFT 样本 jsonl。

来源：51 上 J2 版（render_sft_dataset.py，2026-12-06）逐字拷贝 + 修订：
  修订 1：--base/--chains 缺省从 configs/paths.yaml 读取；
  修订 2：--pool 可选——当链行 img_path 缺失/为 None 时按 id 从 15K pool 反查真实 img 路径
          （51 上 ZH 全量链首轮产物的 img_path=None，渲染前必须用 pool 回填）；
  修订 3：cpr 变体缺 chain 字段（cognition/perception/trans）的行跳过并计数。

每行输出: {id, img_path, prompt_text, answer, variant, src_lang, tgt_lang}。
variant 的 assistant 目标逐字对齐 spec §2.3（四范式定义）：
  direct    = 纯译文（无任何标签）——论文 "only the final translation label"
  simplecot = <think>{src_text}</think><answer>{tgt_text}</answer>
              —— 论文 "OCR 拼接、无显式推理痕迹"（重建假设，见 spec §2.3 注）
  cpr       = <think><cognition>…</cognition><perception>…</perception><trans>…</trans></think>
              <answer>{tgt_text}</answer> —— 论文 §4.2 逐字
模板纪律（spec §3）：绝不手写模板，一律用各基座官方 processor 的
apply_chat_template(..., tokenize=False, add_generation_prompt=True, enable_thinking=False)，
基座差异全部收敛在官方 chat_template 层；推理时 <answer> 提取正则因此跨基座统一。

用法（51 机上）：
  python train/render_sft_dataset.py \
      --chains /mnt/sdb/zwr/Image2Text/paper2_work/data/mit10m_cpr_zhen_all.jsonl \
      --pool /mnt/sdb/zwr/Image2Text/paper2_work/data/mit10m_zhen_15k.jsonl \
      --base-key models.qwen35_4b --variant cpr \
      --out /mnt/sdb/zwr/Image2Text/paper2_work/data/sft_qwen35_cpr_zhen.jsonl
  # 6 变体 = {qwen3vl_4b, qwen35_4b} × {direct, simplecot, cpr}；direct/simplecot 与 cpr 共用同一份
  # canonical 链文件（只取池字段），样本完全同源，只差目标文本（spec §2.4）。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit_paths import get, load_paths  # noqa: E402

LANG_NAME = {"ZH": "Chinese", "EN": "English", "JA": "Japanese", "FR": "French",
             "DE": "German", "ES": "Spanish", "PT": "Portuguese", "IT": "Italian"}


def task_prompt(src, tgt):
    s = LANG_NAME.get(src, src)
    t = LANG_NAME.get(tgt, tgt)
    return f"Translate the text in the image from {s} into {t}."


def build_answer(r, variant):
    """assistant 目标文本（spec §2.3 统一标签格式，跨基座一致）。"""
    if variant == "direct":
        return r["tgt_text"].strip()
    if variant == "simplecot":
        return f"<think>{r['src_text']}</think><answer>{r['tgt_text']}</answer>"
    if variant == "cpr":
        return ("<think>"
                f"<cognition>{r['cognition']}</cognition>"
                f"<perception>{r['perception']}</perception>"
                f"<trans>{r['trans']}</trans>"
                "</think>"
                f"<answer>{r['tgt_text']}</answer>")
    raise SystemExit(f"unknown variant {variant}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="paths.yaml 路径（缺省 <kit>/configs/paths.yaml）")
    ap.add_argument("--chains", default=None,
                    help="canonical 链 jsonl（缺省取 paths.yaml data.cpr_chains_zhen）")
    ap.add_argument("--base", default=None,
                    help="基座权重路径（缺省取 --base-key）")
    ap.add_argument("--base-key", default="models.qwen35_4b",
                    help="paths.yaml 中基座路径的键")
    ap.add_argument("--pool", default=None,
                    help="15K pool jsonl：img_path 缺失时按 id 回填真实 img 路径")
    ap.add_argument("--img-prefix", default=None,
                    help="HF 相对 img 路径的本地映射前缀（MIT-10M images 目录）；"
                         "相对路径不存在时依次尝试 prefix+原路径、prefix+首段目录+文件名")
    ap.add_argument("--variant", required=True, choices=["direct", "simplecot", "cpr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = load_paths(args.config)
    chains = args.chains or get(cfg, "data.cpr_chains_zhen")
    base = args.base or get(cfg, args.base_key)
    if not chains or not base:
        raise SystemExit(f"[FATAL] --chains/--base 未给且 paths.yaml 缺键（chains={chains} base={base}）")

    pool_map = {}
    if args.pool:
        for line in open(args.pool, encoding="utf-8"):
            r = json.loads(line)
            if r.get("id") and r.get("img"):
                pool_map[r["id"]] = r["img"]
        print(f"[pool] id->img map n={len(pool_map)}", flush=True)

    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    print(f"[processor] base={base}", flush=True)

    n_ok = n_missing = n_ncpr = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for line in open(chains, encoding="utf-8"):
            r = json.loads(line)
            img_path = r.get("img_path") or r.get("img")
            if not img_path and args.pool:
                img_path = pool_map.get(r.get("id"))
            if img_path and not os.path.exists(img_path) and args.img_prefix and not os.path.isabs(img_path):
                cand = os.path.join(args.img_prefix, img_path)
                if not os.path.exists(cand):
                    parts = img_path.split("/")
                    cand = os.path.join(args.img_prefix, parts[0], os.path.basename(img_path))
                img_path = cand
            if not img_path or not os.path.exists(img_path):
                n_missing += 1
                continue
            if args.variant == "cpr" and not all(
                    r.get(k) for k in ("cognition", "perception", "trans")):
                n_ncpr += 1
                continue
            prompt = task_prompt(r.get("src_lang", "ZH"), r.get("tgt_lang", "EN"))
            messages = [{"role": "user", "content": [
                {"type": "image", "image": img_path},
                {"type": "text", "text": prompt}]}]
            try:
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False)
            except Exception:
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True)
            answer = build_answer(r, args.variant)
            f.write(json.dumps({"id": r["id"], "img_path": img_path,
                                "prompt_text": text, "answer": answer,
                                "variant": args.variant,
                                "src_lang": r.get("src_lang"), "tgt_lang": r.get("tgt_lang")},
                               ensure_ascii=False) + "\n")
            n_ok += 1
            if args.limit and n_ok >= args.limit:
                break
    print(f"[render done] base={os.path.basename(base)} variant={args.variant} "
          f"ok={n_ok} missing_img={n_missing} no_chain_fields={n_ncpr} -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
