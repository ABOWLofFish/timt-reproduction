#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_timt_sft.py — TIMT 复现 SFT（Direct/SimpleCoT/CPR），全参微调。

来源：51 上 J2 版（fork 自 7 轮调试过的 train_judge_sft.py，2026-12-06）逐字拷贝 + 修订：
  修订 1：--base 缺省从 configs/paths.yaml 读取；--deepspeed 缺省指向套件内 ds_config_zero3.json；
  修订 2：collate 修复——答案段 tokenize 后剥掉多余 BOS（避免 prompt 与 answer 之间出现第二个
          <|begin_of_text|>）；labels 按 mm_token_type_ids==1 掩掉图像 token
          （spec：训练需 mm_token_type_ids（答案段置 0）+ labels.masked_fill）；
  修订 3：--optim 完整选项（adamw_torch / adamw_torch_fused / adamw_8bit / paged_adamw_8bit /
          adafactor；单卡 48G 全参推荐 paged_adamw_8bit，DeepSpeed 下由 HF 注入 DS config）；
  修订 4：加 --lr-scheduler/--warmup-ratio（计划：cosine + warmup 3%）与图像预算探针打印。
其余保留 J2 版行为：image-aware collate、use_cache=False、gradient checkpointing、
processor.image_processor.size 属性赋值（transformers 5.21 kwarg 静默忽略的修复）、
Qwen3.5 的 mm_token_type_ids 由 processor 生成、flash_attention_2 优先（失败回退 sdpa）。

训练目标（spec §2.3）: direct=译文 / simplecot=<think>OCR</think><answer>译文</answer> /
                      cpr=<think><cognition><perception><trans></think><answer>译文</answer>
（目标文本由 render_sft_dataset.py 生成在数据包 answer 字段，本脚本只做编码与 collate。）

用法:
  单卡/冒烟（仅 50 步冒烟用；验证结构率，非正式训练配置）:
    python train/train_timt_sft.py --base-key models.qwen35_4b \
        --train data/sft_qwen35_cpr_zhen.jsonl --variant cpr \
        --out ckpts/smoke_qwen35_cpr --max-steps 50 --batch 2 --accum 2 \
        --size-longest 589824 --optim paged_adamw_8bit
  8 卡 A6000 ZeRO-3 全量（对齐论文超参：全参、3 epochs、lr 3e-5；全局 batch=4×4×8=128）:
    deepspeed --num_gpus 8 train/train_timt_sft.py --base-key models.qwen35_4b \
        --train data/sft_qwen35_cpr_30k.jsonl --variant cpr \
        --out ckpts/qwen35_cpr --epochs 3 --lr 3e-5 --deepspeed train/ds_config_zero3.json \
        --save-steps 200 --batch 4 --accum 4 --size-longest 2457600
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit_paths import get, load_paths  # noqa: E402

import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="paths.yaml 路径（缺省 <kit>/configs/paths.yaml）")
    ap.add_argument("--base", default=None, help="基座权重路径（缺省取 --base-key）")
    ap.add_argument("--base-key", default="models.qwen35_4b",
                    help="paths.yaml 中基座路径的键")
    ap.add_argument("--train", nargs="+", default=None, help="渲染好的 SFT jsonl（可多个，混合双语 30K）")
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--variant", required=True, choices=["direct", "simplecot", "cpr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-scheduler", default="cosine",
                    choices=["linear", "cosine", "cosine_with_restarts", "polynomial",
                             "constant", "constant_with_warmup"])
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--deepspeed", default=None,
                    help="DeepSpeed 配置 json（缺省 None；4 卡全量传 train/ds_config_zero3.json）")
    ap.add_argument("--optim", default="adamw_torch",
                    choices=["adamw_torch", "adamw_torch_fused", "adamw_8bit",
                             "paged_adamw_8bit", "adafactor"],
                    help="单卡 48G 全参用 paged_adamw_8bit；DeepSpeed 下由 HF 注入 DS config")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size-longest", type=int, default=2457600)   # 2.34M px² ≈ 1568²（8×A6000 版默认；单卡/冒烟传 589824）
    ap.add_argument("--size-shortest", type=int, default=65536)   # = 256^2
    ap.add_argument("--max-answer-len", type=int, default=1536)
    args = ap.parse_args()

    cfg = load_paths(args.config)
    base = args.base or get(cfg, args.base_key)
    if not base:
        raise SystemExit(f"[FATAL] --base 未给且 paths.yaml 缺键 {args.base_key}")
    if not args.train:
        raise SystemExit("[FATAL] --train 至少给一个渲染好的 SFT jsonl")

    from transformers import (AutoProcessor, AutoModelForImageTextToText,
                              TrainingArguments, Trainer)

    rows = []
    for p in args.train:
        rows += [json.loads(l) for l in open(p, encoding="utf-8")]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.val:
        val_rows = [json.loads(l) for p in args.val for l in open(p, encoding="utf-8")]
    else:
        n_val = max(1, int(len(rows) * 0.05))
        val_rows, rows = rows[:n_val], rows[n_val:]
    print(f"train={len(rows)} val={len(val_rows)} variant={args.variant} "
          f"eff_batch={args.batch * args.accum}", flush=True)

    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    try:
        processor.image_processor.size = {"longest_edge": args.size_longest,
                                          "shortest_edge": args.size_shortest}
        print(f"image budget set: longest={args.size_longest} shortest={args.size_shortest}",
              flush=True)
    except Exception as e:
        print("size set failed:", e, flush=True)
    # 预算探针：确认 5.21 属性赋值真的生效（pixel_values 形状应随分辨率变化）
    try:
        probe = processor(text=["x"], images=[Image.new("RGB", (1536, 1024))],
                          return_tensors="pt")
        print(f"[budget-probe] pixel_values={tuple(probe['pixel_values'].shape)}", flush=True)
    except Exception as e:
        print("[budget-probe] failed:", e, flush=True)

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            base, torch_dtype=torch.bfloat16, trust_remote_code=True,
            attn_implementation="flash_attention_2")
        print("model loaded (flash_attention_2)", flush=True)
    except Exception as e:
        print("flash_attention_2 failed:", str(e)[:120], "-> fallback sdpa", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(
            base, torch_dtype=torch.bfloat16, trust_remote_code=True)
    print("model loaded (full-param)", flush=True)

    def usable(rs):
        return [r for r in rs if r.get("img_path") and r.get("prompt_text") and r.get("answer")]

    train_ds, val_ds = usable(rows), usable(val_rows)
    print(f"usable train={len(train_ds)} val={len(val_ds)}", flush=True)

    bos_id = processor.tokenizer.bos_token_id

    def collate(batch):
        texts = [b["prompt_text"] for b in batch]
        imgs = []
        for b in batch:
            try:
                imgs.append(Image.open(b["img_path"]).convert("RGB"))
            except Exception:
                imgs.append(Image.new("RGB", (64, 64)))
        enc = processor(text=texts, images=imgs, return_tensors="pt", padding=True)
        a_enc = processor.tokenizer([b["answer"] for b in batch], return_tensors="pt",
                                    padding=True, truncation=True,
                                    max_length=args.max_answer_len)
        input_ids_list, labels_list, mm_list = [], [], []
        for i in range(len(batch)):
            pi = enc["input_ids"][i]
            ai = a_enc["input_ids"][i]
            if bos_id is not None and ai.numel() and ai[0].item() == bos_id:
                ai = ai[1:]  # 拼接时不引入第二个 BOS
            input_ids_list.append(torch.cat([pi, ai]))
            labels_list.append(torch.cat([torch.full_like(pi, -100), ai]))
            mm = enc["mm_token_type_ids"][i] if "mm_token_type_ids" in enc \
                else torch.zeros_like(pi)
            mm_list.append(torch.cat([mm, torch.zeros_like(ai)]))  # 答案段 mm=0
        pad = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True,
                                                    padding_value=pad)
        labels = torch.nn.utils.rnn.pad_sequence(labels_list, batch_first=True,
                                                 padding_value=-100)
        attention_mask = (input_ids != pad).long()
        mm_token_type_ids = torch.nn.utils.rnn.pad_sequence(mm_list, batch_first=True,
                                                            padding_value=0)
        labels = labels.masked_fill(mm_token_type_ids == 1, -100)  # 图像 token 不计损失
        out = {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask,
               "mm_token_type_ids": mm_token_type_ids}
        for k in enc.keys():
            if k not in ("input_ids", "attention_mask", "mm_token_type_ids"):
                out[k] = enc[k]
        return out

    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs if args.max_steps < 0 else 1,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr, bf16=True,
        lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=args.warmup_ratio,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, save_strategy="steps", save_steps=args.save_steps,
        eval_strategy="steps", eval_steps=args.save_steps,
        save_total_limit=2, report_to=[], remove_unused_columns=False,
        seed=args.seed, dataloader_num_workers=8, dataloader_pin_memory=False,
        deepspeed=args.deepspeed, resume_from_checkpoint=args.resume,
        optim=args.optim,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds,
                      eval_dataset=val_ds, data_collator=collate)
    trainer.train()
    trainer.save_model(args.out)
    print("SFT DONE", flush=True)


if __name__ == "__main__":
    main()
