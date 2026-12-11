#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""grpo_mt3_rule.py — MT3 式规则奖励 GRPO（目标②复现基线）生产脚本：全参、8×A6000。

fork 自 51 上验证过的 grpo_run.py（encode_for_gen / logprob / advantage / 评测早停 同款管线），
生产化修订（2026-12-11 用户定稿）：
  1. **全量数据**：默认训练池 = 完整 15K（--data 可给多个文件 = 双语 30K），不再默认 2K 子集；
     2K 子集（data/mt3_subset_2k.py）仅保留给冒烟/小规模调试。
  2. **8 卡 DDP + 全参 + 8bit Adam**：torchrun 启动（--nproc_per_node=8）；
     全局 B 的采样由共享 rng 决定 → 不同 world size 下采样完全一致（可复现）；
     每 rank 分片 B/world 个 prompt × G 个 rollout，每步每 rank 固定 B_local×G 次 backward
     （空译文也参与 loss 占位 → DDP 各 rank 梯度归约对齐）。默认全参（㉓ 修订：MT3 系为全参 RL）；
     --lora 仅供单卡冒烟。显存预算（48G A6000）：policy 8.8 + grads 8.8 + 8bit 状态 8.8
     + ref 8.8 ≈ 35GB + 激活（grad ckpt），单卡全参可容；仍紧可 --lora 或减小 B。
  3. **单卡/多卡同一入口**：无 torchrun 环境变量时自动退单卡（world=1），冒烟可直接跑。
  4. 规则奖励（计划 §5.1，权重自定脚注声明）：
       r = 0.5·charBLEU/100 + 0.3·charChrF/100 + 0.2·METEOR − 0.001·len(cand) − 长度罚
     长度罚：|len_hyp−len_ref|/len_ref > 0.3 时 −0.2；空译文（解析失败）−0.3。
     METEOR 用 nltk；无 nltk/wordnet 时 0.5/0.3 重归一化并告警（脚注声明）。
  5. zero-start：policy = Qwen3.5-4B / Qwen3-VL-4B Instruct 裸基座（12-03 定稿：用自家基座，
     论文原 Qwen2.5-VL-7B 弃用）；KL 锚定冻结基座（β=0.04）。
  6. held-out 三闸：每 --eval-every 步跑 MIT-10M ZH-EN test 100 + MMTIT other2en 100
     （rank0 执行，早停信号广播全 rank）；连续 --early-stop 点下降且低于最佳−2 → 终止。
  7. 断点：每 --ckpt-every 步存 ckpt（保留最近 2 个，自动清理）；--resume 续训。

时间账（实测折算）：4B 单遍 rollout ≈ 18–20s。B=32×G=8（每 rank 4 prompt×8 rollout=32 次）
每步 ≈ 10–11 分钟 → 15K/32 ≈ 469 步 ≈ 3.5–4 天；B=16×G=8 → 313 步 ≈ 2–3 天。
**B=32×G=16 每步 4–5h 的教训勿踩**（11-19 实测，见 README §4）。

用法:
  单卡冒烟（0.5 天，判据：mean_r 随步数上升 + held-out charBLEU 无崩塌）:
    python train/grpo_mt3_rule.py --lora --steps 8 --B 2 --G 2 \
        --data $WORK/data/mt3_rl_zhen_2k.jsonl --out $WORK/models/mt3_rule_smoke
  8 卡正式（ZH-EN 15K 全量，B=32×G=8，469 步）:
    torchrun --nproc_per_node=8 train/grpo_mt3_rule.py \
        --data $WORK/data/mit10m_zhen_15k.jsonl --out $WORK/models/mt3_rule_zhen \
        --B 32 --G 8
  8 卡双语 30K（两个 pool 一起喂，938 步；按行内 src_lang 自动选 task 文案）:
    torchrun --nproc_per_node=8 train/grpo_mt3_rule.py \
        --data $WORK/data/mit10m_zhen_15k.jsonl $WORK/data/mit10m_enzh_15k.jsonl \
        --out $WORK/models/mt3_rule_30k --B 32 --G 8
  Qwen3-VL-4B 基座（矩阵第二列）: 加 --base-key models.qwen3vl_4b
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit_paths import get, load_paths  # noqa: E402

import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_TASK_ZH2EN = ("Translate the text in the image from ZH into EN. "
                      "Please output the translation directly without any explanation or other words:")
DEFAULT_TASK_EN2ZH = ("Translate the text in the image from EN into ZH. "
                      "Please output the translation directly without any explanation or other words:")


# ---------------- 指标（套件统一自实现，顺序不变） ----------------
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


_METEOR_OK = None


def meteor(hyp, ref):
    """nltk METEOR（0..1）；nltk/wordnet 不可用时返回 None（调用方重归一化权重）。"""
    global _METEOR_OK
    if _METEOR_OK is None:
        try:
            from nltk.translate.meteor_score import meteor_score  # noqa: F401
            _METEOR_OK = True
        except Exception:
            _METEOR_OK = False
    if not _METEOR_OK:
        return None
    try:
        from nltk.translate.meteor_score import meteor_score
        return meteor_score([ref.split()], hyp.split())
    except Exception:
        return None


def rule_reward(cand, ref, w_bleu=0.5, w_chrf=0.3, w_meteor=0.2, len_pen=0.2,
                len_thresh=0.3):
    """MT3 式规则奖励（计划 §5.1）。返回 (r, 分解 dict)。"""
    if not cand:
        return -0.3, {"bleu": 0.0, "chrf": 0.0, "meteor": 0.0, "len_pen": 0.0, "parse_fail": True}
    b = char_bleu(cand, ref) / 100.0
    c = char_chrf(cand, ref) / 100.0
    m = meteor(cand, ref)
    comp = {"bleu": b, "chrf": c, "meteor": m, "parse_fail": False}
    if m is None:
        # 无 nltk：0.5/0.3 重归一化，METEOR 分量记 0（脚注声明）
        wsum = w_bleu + w_chrf
        r = w_bleu / wsum * b + w_chrf / wsum * c if wsum > 0 else b
    else:
        r = w_bleu * b + w_chrf * c + w_meteor * m
    r -= 0.001 * len(cand)
    lp = 0.0
    len_ref = len(char_ngrams(ref, 1))
    len_hyp = len(char_ngrams(cand, 1))
    if len_ref and abs(len_hyp - len_ref) / len_ref > len_thresh:
        lp = -len_pen
    r += lp
    comp["len_pen"] = lp
    return r, comp


# ---------------- 分布式小工具（纯函数，可本地单测） ----------------
def split_work(rank, world, total):
    """把 total 份工作均分到 world 个 rank，返回 (start, count)。"""
    base, rem = divmod(total, world)
    start = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return start, count


def sample_prompt_indices(rng, n_pool, n_prompts):
    """共享 rng 抽 n_prompts 个池下标（所有 rank 同 seed → 跨 world size 可复现）。"""
    return [rng.randrange(n_pool) for _ in range(n_prompts)]


def init_dist():
    """torchrun 下初始化 nccl；否则单卡。返回 (rank, world)。"""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        return rank, world
    return 0, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="paths.yaml 路径（缺省 <kit>/configs/paths.yaml）")
    ap.add_argument("--base", default=None, help="基座权重路径（缺省取 --base-key）")
    ap.add_argument("--base-key", default="models.qwen35_4b",
                    help="paths.yaml 中基座路径的键（两基座矩阵第二列用 models.qwen3vl_4b）")
    ap.add_argument("--data", nargs="+", default=None,
                    help="训练池 jsonl（缺省 paths.yaml data.trans_zhen_15k；多文件=双语混合）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=0,
                    help="总步数；0=自动 ceil(池大小/B)（1 epoch）")
    ap.add_argument("--B", type=int, default=32, help="全局每步 prompt 数（跨 rank 分片）")
    ap.add_argument("--G", type=int, default=8, help="每 prompt rollout 数")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--early-stop", type=int, default=3,
                    help="连续 N 评测点下降且低于最佳−2 则早停（三闸）")
    ap.add_argument("--lora", action="store_true",
                    help="LoRA r=16（单卡冒烟/调试；正式全参跑不加此参数）")
    ap.add_argument("--task-zh2en", default=DEFAULT_TASK_ZH2EN)
    ap.add_argument("--task-en2zh", default=DEFAULT_TASK_EN2ZH)
    ap.add_argument("--img-prefix", default=None,
                    help="img 为相对路径时拼前缀（51 本地池为绝对路径，无需给）")
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, world = init_dist()
    is_main = (rank == 0)

    cfg = load_paths(args.config)
    base_path = args.base or get(cfg, args.base_key)
    data_paths = args.data or [get(cfg, "data.trans_zhen_15k")]
    if not base_path or not any(data_paths):
        raise SystemExit(f"[FATAL] base={base_path} data={data_paths}")

    from transformers import AutoProcessor, AutoModelForImageTextToText

    device = torch.device("cuda", torch.cuda.current_device() if world > 1 else 0)
    policy = AutoModelForImageTextToText.from_pretrained(
        base_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation="flash_attention_2").to(device)
    if args.resume:
        if args.lora:
            from peft import PeftModel
            policy = PeftModel.from_pretrained(policy, args.resume, is_trainable=True)
        else:
            policy = AutoModelForImageTextToText.from_pretrained(
                args.resume, torch_dtype=torch.bfloat16, trust_remote_code=True,
                attn_implementation="flash_attention_2").to(device)
        if is_main:
            print(f"[resume] {args.resume}", flush=True)
    elif args.lora:
        from peft import LoraConfig, get_peft_model, TaskType
        policy = get_peft_model(policy, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
            task_type=TaskType.CAUSAL_LM))
        if is_main:
            print("[policy] LoRA r=16（冒烟）", flush=True)
    else:
        if is_main:
            print("[policy] full-param（正式）", flush=True)
    policy.gradient_checkpointing_enable()
    policy.config.use_cache = False   # grad ckpt 与 cache 冲突（GRPO 血泪）

    ref = AutoModelForImageTextToText.from_pretrained(
        base_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation="flash_attention_2").to(device)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()

    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        try:
            policy.enable_input_require_grads()   # DDP + grad ckpt 必需
        except Exception:
            pass
        ddp_policy = DDP(policy, device_ids=[torch.cuda.current_device()],
                         find_unused_parameters=args.lora)  # LoRA 时基座参数无梯度，需 True
        train_model = ddp_policy
    else:
        train_model = policy
    if is_main:
        print(f"[dist] rank={rank} world={world}", flush=True)

    if args.lora:
        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)
    else:
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.PagedAdamW8bit(
                [p for p in policy.parameters() if p.requires_grad], lr=args.lr)
            if is_main:
                print("[optim] PagedAdamW8bit（全参 8bit Adam）", flush=True)
        except Exception as e:
            opt = torch.optim.AdamW(
                [p for p in policy.parameters() if p.requires_grad], lr=args.lr)
            if is_main:
                print(f"[optim] fallback AdamW ({e})", flush=True)

    processor = AutoProcessor.from_pretrained(base_path, trust_remote_code=True)
    try:
        processor.image_processor.size = {"longest_edge": 589824, "shortest_edge": 65536}  # 768px
    except Exception:
        pass

    rows = []
    for dp in data_paths:
        rows += [json.loads(l) for l in open(dp, encoding="utf-8")]
    n_pool = len(rows)
    steps = args.steps if args.steps > 0 else math.ceil(n_pool / args.B)
    per_rank = split_work(rank, world, args.B)[1]
    if is_main:
        print(f"[data] pool={n_pool} files={data_paths} steps={steps} B={args.B} G={args.G} "
              f"per-rank prompts/step={per_rank}", flush=True)

    def resolve_img(r):
        img = r.get("img") or r.get("img_path")
        if img and not os.path.isabs(img) and args.img_prefix:
            cand = os.path.join(args.img_prefix, img)
            if os.path.exists(cand):
                return cand
            cand2 = os.path.join(args.img_prefix, os.path.basename(img))
            if os.path.exists(cand2):
                return cand2
        return img

    def task_for(r):
        src = (r.get("src_lang") or "").upper()
        return args.task_en2zh if src == "EN" else args.task_zh2en

    # held-out 评测集（三闸素材；由 rank0 执行）
    evals = []
    mit_jsonl = get(cfg, "data.mit10m_test_zh_jsonl")
    mit_imgs = get(cfg, "data.mit10m_test_zh_imgs")
    if mit_jsonl:
        mit_rows = [json.loads(l) for l in open(mit_jsonl, encoding="utf-8")
                    if json.loads(l).get("tgt_lang") == "EN"]
        evals.append({"name": "mit10m_zhen_test", "rows": [
            {"img": os.path.join(mit_imgs, os.path.basename(r["img"])), "ref": r["tgt_text"]}
            for r in mit_rows]})
    mm_ann = get(cfg, "data.mmtit_annotation")
    mm_imgs = get(cfg, "data.mmtit_images")
    if mm_ann:
        mm = [json.loads(l) for l in open(mm_ann, encoding="utf-8")]
        mm = random.Random(7).sample(mm, min(100, len(mm)))
        evals.append({"name": "mmtit_o2en_100", "rows": [
            {"img": os.path.join(mm_imgs, a["image_id"]), "ref": a["translation_en"]}
            for a in mm]})
    if is_main:
        print(f"[eval-sets] {[e['name'] for e in evals]}", flush=True)

    def encode_for_gen(img, text, do_sample, max_new):
        policy.eval()
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": text},
        ]}]
        try:
            t = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            t = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[t], images=[img], return_tensors="pt").to(device)
        with torch.no_grad():
            gen = policy.generate(**inputs, max_new_tokens=max_new, do_sample=do_sample,
                                  temperature=args.temp if do_sample else None,
                                  top_p=0.95 if do_sample else None)
        ids = gen[0][inputs["input_ids"].shape[1]:]
        out_text = processor.decode(ids, skip_special_tokens=True).strip()
        torch.cuda.empty_cache()
        return out_text, inputs, ids

    def logprob(ids, inputs, model, need_grad=False):
        ctx = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx:
            full = torch.cat([inputs["input_ids"][0], ids]).unsqueeze(0)
            attn = torch.ones_like(full)
            mm = inputs.get("mm_token_type_ids")
            mm_full = torch.cat([mm[0], torch.zeros_like(ids).to(device)]).unsqueeze(0) \
                if mm is not None else None
            out = model(input_ids=full, attention_mask=attn,
                        mm_token_type_ids=mm_full,
                        pixel_values=inputs["pixel_values"],
                        image_grid_thw=inputs["image_grid_thw"])
            logits = out.logits[0, inputs["input_ids"].shape[1] - 1:-1]
            torch.cuda.empty_cache()
            lps = F.log_softmax(logits, dim=-1).float()
            torch.cuda.empty_cache()
            return lps.gather(1, ids.unsqueeze(1)).squeeze(1).sum()

    eval_history, best_bleu = {}, {}
    meteor_warned = False
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, f"log_rank{rank}.jsonl")
    log_f = open(log_path, "a", encoding="utf-8")

    for step in range(steps):
        rng = random.Random(args.seed * 100003 + step)
        idxs = sample_prompt_indices(rng, n_pool, args.B)
        start, count = split_work(rank, world, args.B)
        my_idxs = idxs[start:start + count]

        step_rs, step_bleus_c, step_chrfs_c, step_meteors, loss_items = [], [], [], [], []
        opt.zero_grad()
        for idx in my_idxs:
            a = rows[idx]
            img = Image.open(resolve_img(a)).convert("RGB")
            ref_text = a.get("tgt_text")
            task = task_for(a)
            cands, rs, stored = [], [], []
            for g in range(args.G):
                cand, enc, ids1 = encode_for_gen(img, task, do_sample=True, max_new=args.max_new)
                cands.append(cand)
                stored.append((enc, ids1))
                r, comp = rule_reward(cand, ref_text)
                rs.append(r)
                step_bleus_c.append(comp["bleu"])
                step_chrfs_c.append(comp["chrf"])
                if comp["meteor"] is not None:
                    step_meteors.append(comp["meteor"])
                elif not meteor_warned and is_main:
                    meteor_warned = True
                    print("[WARN] nltk/wordnet 不可用，METEOR 分量权重已重归一化到 "
                          "charBLEU/charChrF（pip install nltk && python -m nltk.downloader "
                          "wordnet omw-1.4）", flush=True)
            rs_t = torch.tensor(rs, dtype=torch.float32, device=device)
            adv = (rs_t - rs_t.mean()) / (rs_t.std() + 1e-6)
            for g in range(args.G):
                enc, ids1 = stored[g]
                policy.eval()
                # 空译文也参与 loss（零梯度但保证 DDP 各 rank backward 次数对齐）
                lp_pol = logprob(ids1, enc, train_model, need_grad=True)
                lp_ref = logprob(ids1, enc, ref, need_grad=False)
                ratio = torch.exp(torch.tensor(lp_pol - lp_ref, device=device))
                surr = -torch.min(ratio * adv[g],
                                  torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv[g])
                kl = lp_ref - lp_pol
                loss = surr + args.kl_beta * kl
                (loss / (args.B * args.G)).backward()
                loss_items.append(loss.item())
                del loss, surr, kl, ratio, lp_pol, lp_ref
            torch.cuda.empty_cache()
            step_rs.extend(rs)
        torch.nn.utils.clip_grad_norm_(
            [p for p in train_model.parameters() if p.requires_grad], 1.0)
        opt.step()

        # 汇总本步统计（各 rank 本地分片求和）
        local = {"n": len(step_rs), "sum_r": sum(step_rs),
                 "sum_b": sum(step_bleus_c), "sum_c": sum(step_chrfs_c),
                 "sum_m": sum(step_meteors), "n_m": len(step_meteors),
                 "sum_loss": sum(loss_items), "n_loss": len(loss_items)}
        if world > 1:
            import torch.distributed as dist
            for k, v in list(local.items()):
                t = torch.tensor(float(v), device=device)
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                local[k] = t.item()
        if is_main:
            mean_r = local["sum_r"] / max(1, local["n"])
            mean_b = local["sum_b"] / max(1, local["n"])
            mean_c = local["sum_c"] / max(1, local["n"])
            mean_m = local["sum_m"] / max(1, local["n_m"])
            mean_loss = local["sum_loss"] / max(1, local["n_loss"])
            print(f"step={step} loss={mean_loss:.4f} mean_r={mean_r:+.3f} "
                  f"bleu_c={mean_b:.3f} chrf_c={mean_c:.3f} meteor_c={mean_m:.3f}", flush=True)
            log_f.write(json.dumps({"step": step, "loss": mean_loss, "mean_r": mean_r,
                                    "bleu_c": mean_b, "chrf_c": mean_c, "meteor_c": mean_m})
                        + "\n")
            log_f.flush()

        if (step + 1) % args.ckpt_every == 0 or step == steps - 1:
            if is_main:
                ckpt_dir = f"{args.out}_ckpt{step + 1}"
                policy.save_pretrained(ckpt_dir)
                print(f"[saved] {ckpt_dir}", flush=True)
                parent = os.path.dirname(os.path.abspath(args.out))
                prefix = os.path.basename(args.out) + "_ckpt"
                keep = sorted(
                    [d for d in os.listdir(parent) if d.startswith(prefix)
                     and re.search(r"\d+$", d)],
                    key=lambda d: int(re.search(r"(\d+)$", d).group(1)))
                for old in keep[:-2]:
                    shutil.rmtree(os.path.join(parent, old), ignore_errors=True)
            if world > 1:
                import torch.distributed as dist
                dist.barrier()

        stop = False
        if (step + 1) % args.eval_every == 0:
            if is_main:
                for es in evals:
                    bleus = []
                    for row in es["rows"]:
                        if not os.path.exists(row["img"]):
                            continue
                        img = Image.open(row["img"]).convert("RGB")
                        cand, _, _ = encode_for_gen(img, args.task_zh2en, do_sample=False,
                                                    max_new=args.max_new)
                        if cand:
                            bleus.append(char_bleu(cand, row["ref"]))
                    if not bleus:
                        continue
                    mb = sum(bleus) / len(bleus)
                    hist = eval_history.setdefault(es["name"], [])
                    hist.append(mb)
                    best = best_bleu.get(es["name"], -1.0)
                    best_bleu[es["name"]] = max(best, mb)
                    print(f"[eval] step={step + 1} {es['name']} charBLEU={mb:.1f} "
                          f"(best={best_bleu[es['name']]:.1f})", flush=True)
                    if len(hist) >= args.early_stop + 1:
                        tail = hist[-(args.early_stop + 1):]
                        if all(tail[i] > tail[i + 1] for i in range(len(tail) - 1)) \
                                and tail[-1] < best_bleu[es["name"]] - 2:
                            print(f"[EARLY STOP] {es['name']} 连续下降 {tail}，最佳 "
                                  f"{best_bleu[es['name']]:.1f}，终止", flush=True)
                            stop = True
            if world > 1:
                import torch.distributed as dist
                flags = [stop]
                dist.broadcast_object_list(flags, src=0)
                stop = flags[0]
            if stop:
                break

    if is_main:
        policy.save_pretrained(f"{args.out}_final")
        json.dump({"eval_history": eval_history, "best_bleu": best_bleu},
                  open(f"{args.out}_final/eval_history.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    log_f.close()
    if world > 1:
        import torch.distributed as dist
        dist.barrier()
    if is_main:
        print("MT3-RULE GRPO DONE", flush=True)


if __name__ == "__main__":
    main()
