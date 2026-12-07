#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_cpr_chain.py — CPR-Trans 三阶段 C-P-R 推理链生成（flash 多模态 API）。

来源：51 上 J1/J1b 验证版（2026-12-06/07，gen_cpr_chain.py v2）逐字拷贝 + 修订：
  修订 1：API 配置支持两种端点格式（load_api 自动识别）——
          OpenAI 兼容  {api_key, base_url, model}            → POST {base}/chat/completions
          Anthropic 兼容 {ANTHROPIC_AUTH_TOKEN, ANTHROPIC_BASE_URL, model}
                                                             → POST {base}/v1/messages
          （51 上 ds_env_v2.json 为 OpenAI 格式且已验证；旧 ds_env.json 为 Anthropic 格式）
  修订 2：--in / --api 缺省从 configs/paths.yaml 读取（--config 可覆盖）。
  修订 3：img 字段兼容（pool 行字段为 img，链行字段为 img_path）。

三阶段管线（timt_reproduction_data_spec.md §2.2，论文 Fig.3 同构）：
  Step1 仅图像 → <cognition>（禁止读字）；Step2 图像+OCR+cognition → <perception>（必须对齐 OCR）；
  Step3 图像+OCR+译文 → <trans>。每样本 3 次 API 调用（阶段隔离是数据质量核心）。
  提示词为 51 上 J1b 修复后的验证版：P_COG 加"generic reference"禁令（修复 cognition 100% 读字）、
  P_PER 强制逐区块 VERBATIM 引用（修复 perception recall=0.00）。
  注：P_COG 措辞相对 spec §2.2 原文有 J1b 修订（"Do NOT quote or transcribe"替代
  "Explicitly do NOT recognize or transcribe"，并增"refer to text regions generically"），
  该修订为 51 实测后的闸口修复，与 spec 的"禁读字"语义一致。

四道质量闸口（G1）：
  G1 三段均非空、无 JSON/标签残留（TAG_RESIDUE）；
  G2 <perception> 与 src_text 字符重合率（转写召回）≥ 0.7；
  G3 <cognition> 禁读字：ZH 源文字符级 LCS≥5 或正文汉字≥8 判违规；拉丁源文(EN)词级 LCS≥4 判违规
     （J1b 修复：字符级 LCS 对英文描述误伤严重 → EN 改词级）；
  G4 每阶段解析失败重试 1 次，仍失败丢弃（记入 <out>.dropped；目标丢弃率 <5%）。

用法（51 机上，路径默认来自 configs/paths.yaml）：
  python data/gen_cpr_chain.py \
      --in /mnt/sdb/zwr/Image2Text/paper2_work/data/mit10m_zhen_remaining.jsonl \
      --out /mnt/sdb/zwr/Image2Text/paper2_work/data/mit10m_cpr_zhen_chains.jsonl \
      --api configs/ds_env.json --concurrency 12 --max_retry 2 --mode three_stage --limit 500
  # 试产 500 → 人工抽检 20 → 全量 30K（成本≈90K 次调用，flash 档估算 150–450 元）
"""
import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit_paths import get, load_paths, resolve_in_kit  # noqa: E402

# ---------------- prompts（spec §2.2 + J1b 修复，51 验证版逐字） ----------------
P_COG = """Describe the global visual context of this image: the objects, the overall layout, and the background. Do NOT quote or transcribe any text characters; refer to text regions generically (e.g., "a red banner", "a caption area"). Output ONLY a single paragraph (no JSON, no tags)."""
P_PER = """Below are human OCR annotations of the text in the image (ground truth, do not modify or add text):
[OCR]: {src}
And a scene cognition: {cog}
For EACH text region in reading order: (1) first quote its exact text — copy the region's text VERBATIM from the OCR above (it must be a contiguous substring of the OCR), (2) then describe its location, layout role and reading order. Your quotes must together cover ALL text in the OCR. Output ONLY a single paragraph (no JSON, no tags)."""
P_TRANS = """[OCR]: {src}
[Reference translation]: {tgt}
Explain the translation reasoning process: how the visual context and textual understanding are integrated to derive the final translation. Output ONLY a single paragraph (no JSON, no tags)."""

# ---------------- gates ----------------
TAG_RESIDUE = re.compile(r"<[a-zA-Z/]+>|\{[\"']|```")


def lcs_len(a, b):
    """字符级最长公共子串长度（O(nm) 空间 O(m)）。"""
    n, m = len(a), len(b)
    prev = [0] * (m + 1)
    best = 0
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def word_lcs(a, b):
    """词级最长公共子串长度（词数）。"""
    aw, bw = a.split(), b.split()
    n, m = len(aw), len(bw)
    prev = [0] * (m + 1)
    best = 0
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = aw[i - 1]
        for j in range(1, m + 1):
            if ai == bw[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def strip_ws(s):
    return re.sub(r"[\s\W]", "", s)


def gate_cognition(s, src, lang="ZH"):
    """G3 cognition 禁读字。ZH 源文：字符级 LCS>=5 或正文汉字>=8 判引用；
    拉丁系源文(EN 等)：词级 LCS>=4 判引用（J1b：字符级 LCS 对英文误伤）。"""
    if not s or TAG_RESIDUE.search(s):
        return False, "empty_or_tag_residue"
    if not strip_ws(src):
        return True, ""
    if lang == "ZH":
        l = lcs_len(strip_ws(s).lower(), strip_ws(src).lower())
        cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
        if l >= 5 or cjk >= 8:
            return False, f"quotes_text(lcs={l},cjk={cjk})"
        return True, ""
    w = word_lcs(s.lower(), src.lower())
    if w >= 4:
        return False, f"quotes_text(word_lcs={w})"
    return True, ""


def gate_perception(s, src):
    """G2 perception 与 OCR 的字符重合率（转写召回）≥ 0.7。"""
    if not s or TAG_RESIDUE.search(s):
        return False, "empty_or_tag_residue"
    s_c, src_c = strip_ws(s), strip_ws(src)
    if not src_c:
        return True, "no_src"
    recall = len(set(src_c) & set(s_c)) / len(set(src_c))
    return recall >= 0.7, f"recall={recall:.2f}"


def gate_trans(s):
    return (bool(s) and not TAG_RESIDUE.search(s)), "empty_or_tag_residue"


# ---------------- API ----------------
def load_api(path):
    """自动识别两种端点格式；OpenAI 格式优先。"""
    cfg = json.load(open(path, encoding="utf-8"))
    if cfg.get("api_key"):
        cfg["endpoint_style"] = "openai"
        return cfg
    if cfg.get("ANTHROPIC_AUTH_TOKEN") or (cfg.get("url") and cfg.get("token")):
        cfg["endpoint_style"] = "anthropic"
        return cfg
    raise SystemExit(f"[FATAL] cannot parse API config {path}; keys={list(cfg.keys())}。"
                     f"需要 OpenAI 格式 {{api_key, base_url, model}} 或 "
                     f"Anthropic 格式 {{ANTHROPIC_AUTH_TOKEN, ANTHROPIC_BASE_URL, model}}，"
                     f"模板见 configs/ds_env.json.example")


def _post(url, payload, headers, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def call_openai(cfg, img_b64, text_prompt):
    base = (cfg.get("base_url") or "https://api.deepseek.com/v1").rstrip("/")
    payload = {
        "model": cfg.get("model", "deepseek-chat"),
        "messages": [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": text_prompt},
        ]}],
        "temperature": 0.3, "max_tokens": 512,
    }
    body = _post(f"{base}/chat/completions", payload,
                 {"Authorization": f"Bearer {cfg['api_key']}",
                  "Content-Type": "application/json"})
    return body["choices"][0]["message"]["content"].strip()


def call_anthropic(cfg, img_b64, text_prompt):
    base = (cfg.get("ANTHROPIC_BASE_URL") or cfg.get("url", "")).rstrip("/")
    url = base if base.endswith("/messages") else f"{base}/v1/messages"
    payload = {
        "model": cfg.get("model") or cfg.get("anthropic_model") or "deepseek-chat",
        "max_tokens": 512, "temperature": 0.3,
        "messages": [{"role": "user", "content": [
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
            {"type": "text", "text": text_prompt},
        ]}],
    }
    body = _post(url, payload,
                 {"x-api-key": cfg.get("ANTHROPIC_AUTH_TOKEN") or cfg.get("token"),
                  "anthropic-version": "2023-06-01",
                  "content-type": "application/json"})
    return "".join(b.get("text", "") for b in body.get("content", [])
                   if b.get("type") == "text").strip()


def call_llm(cfg, img_b64, text_prompt, stage):
    fn = call_openai if cfg.get("endpoint_style") == "openai" else call_anthropic
    try:
        return fn(cfg, img_b64, text_prompt)
    except Exception as e:
        raise RuntimeError(f"{stage}: {type(e).__name__}: {e}")


# ---------------- per-sample pipeline ----------------
def process(row, cfg):
    img_path = row.get("img_path") or row.get("img")
    try:
        img_b64 = base64.b64encode(open(img_path, "rb").read()).decode()
    except Exception as e:
        return None, f"img_read_fail:{e}"
    try:
        out = {}
        lang = row.get("src_lang", "ZH")
        c = call_llm(cfg, img_b64, P_COG, "cognition")
        ok, why = gate_cognition(c, row["src_text"], lang)
        if not ok:
            c = call_llm(cfg, img_b64, P_COG, "cognition")
            ok, why = gate_cognition(c, row["src_text"], lang)
        if not ok:
            return None, f"cognition_gate:{why}"
        out["cognition"] = c
        p = call_llm(cfg, img_b64, P_PER.format(src=row["src_text"], cog=c), "perception")
        ok, why = gate_perception(p, row["src_text"])
        if not ok:
            p = call_llm(cfg, img_b64, P_PER.format(src=row["src_text"], cog=c), "perception")
            ok, why = gate_perception(p, row["src_text"])
        if not ok:
            return None, f"perception_gate:{why}"
        out["perception"] = p
        t = call_llm(cfg, img_b64, P_TRANS.format(src=row["src_text"], tgt=row["tgt_text"]), "trans")
        ok, why = gate_trans(t)
        if not ok:
            t = call_llm(cfg, img_b64, P_TRANS.format(src=row["src_text"], tgt=row["tgt_text"]), "trans")
            ok, why = gate_trans(t)
        if not ok:
            return None, f"trans_gate:{why}"
        out["trans"] = t
        out.update({k: row.get(k) for k in ("id", "src_lang", "tgt_lang",
                                            "difficulty", "cate_id", "src_text", "tgt_text")})
        out["img_path"] = img_path  # 写已解析的路径（pool 行字段名为 img）
        return out, ""
    except Exception as e:
        return None, f"api_error:{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="paths.yaml 路径（缺省 <kit>/configs/paths.yaml）")
    ap.add_argument("--in", dest="fin", default=None,
                    help="输入 pool jsonl（缺省取 paths.yaml data.trans_zhen_15k）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--api", default=None,
                    help="API 配置 json（缺省取 paths.yaml api；模板 ds_env.json.example）")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--max_retry", type=int, default=2)
    ap.add_argument("--mode", choices=["three_stage", "single"], default="three_stage")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.mode != "three_stage":
        raise SystemExit("single mode not implemented; use --mode three_stage")

    cfg_paths = load_paths(args.config)
    fin = args.fin or get(cfg_paths, "data.trans_zhen_15k")
    api_path = resolve_in_kit(args.api or get(cfg_paths, "api") or "configs/ds_env.json")
    if not fin:
        raise SystemExit("[FATAL] --in 未给且 paths.yaml 无 data.trans_zhen_15k")
    if not os.path.exists(api_path):
        raise SystemExit(f"[FATAL] API 配置不存在：{api_path}（请先 cp configs/ds_env.json.example "
                         f"configs/ds_env.json 并填入 key）")

    cfg = load_api(api_path)
    rows = [json.loads(l) for l in open(fin, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    print(f"[start] n={len(rows)} concurrency={args.concurrency} "
          f"endpoint={cfg.get('endpoint_style')} model={cfg.get('model') or cfg.get('anthropic_model')} "
          f"in={fin}", flush=True)

    done, dropped = 0, []
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as f, ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(process, r, cfg): r for r in rows}
        for fut in as_completed(futs):
            out, why = fut.result()
            done += 1
            if out is None:
                dropped.append((futs[fut].get("id"), why))
            else:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if done % 20 == 0:
                rate = done / max(time.time() - t0, 1)
                print(f"[progress] {done}/{len(rows)} rate={rate:.2f}/s "
                      f"dropped={len(dropped)}", flush=True)
    print(f"[done] ok={len(rows)-len(dropped)} dropped={len(dropped)} "
          f"({len(dropped)/max(len(rows),1)*100:.1f}%)", flush=True)
    with open(args.out + ".dropped", "w", encoding="utf-8") as f:
        for i, w in dropped:
            f.write(f"{i}\t{w}\n")
    print(f"[dropped-list] {args.out}.dropped", flush=True)


if __name__ == "__main__":
    main()
