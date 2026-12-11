# TIMT 复现套件：CPR-Trans 式图文翻译 SFT + MT3 式规则奖励 RL

> 本套件可从零复现两条 TIMT 复现线（`timt_reproduction_plan.md` 目标① + 目标②），
> **完整训练矩阵 = 2 基座 × 4 变体 = 8 次训练**：
> {Qwen3-VL-4B-Instruct, Qwen3.5-4B} × {Direct, SimpleCoT, CPR, **MT3-RL**}。
> - **① CPR-Trans 式 SFT**（6 变体，Step 2–8）：训练数据 = MIT-10M 中英子集 30K
>   （ZH-EN 15K + EN-ZH 15K，seed 42，easy/medium/hard = 4,500/4,500/6,000）。
> - **② MT3 式规则奖励 RL**（2 变体，Step 9）：两基座 zero-start、**全量 15K 池**（可双语 30K）、
>   **全参 8×A6000 DDP + 8bit Adam**，GRPO 奖励 = 0.5·charBLEU + 0.3·charChrF + 0.2·METEOR
>   （MT3 未披露权重 → 自定，脚注声明）。
> 评测 = MMTIT-Bench（charBLEU/charChrF/可选 COMET）+ MIT-10M test + OCRMT30K（两线共用）。
> 口径与规格书完全对齐：`paper2_litreview/timt_reproduction_data_spec.md`（v2）+
> `timt_reproduction_plan.md` + `ops/exec_runbook_w1.md` + `实验记录.md`。
>
> 目标机：59.77.5.51（A6000-2，共享机，冒烟/排队）+ 8×A6000 独占目标机（正式训练）。
> **所有命令可直接粘贴执行。**

---

## 0. 一页总览

```
原始 MIT-10M ZH-EN / EN-ZH jsonl (211,660 / 349,690 行)
   │  sample_trans_data.py（seed 42，难度分层 4,500/4,500/6,000，自检与已建 id 清单逐位一致）
   ▼
15K × 2 pool（= HF 数据集 quisso/timt_reproduction 发布的 trans_{zhen,enzh}_15k.jsonl；id 清单随套件发布）
   │  C-P-R 链（= HF 数据集发布的 cpr_chains_{zhen,enzh}.jsonl；如需重新生产见 Step 3 附录）
   ▼
canonical 链文件（只存一次：cognition/perception/trans + 池字段）
   │  render_sft_dataset.py --base-key {qwen3vl_4b,qwen35_4b} × 3 变体（官方 chat_template 渲染）
   ▼
6 个 SFT 数据包（同一 30K 池，仅 assistant 目标不同 → Direct/SimpleCoT/CPR 只差目标文本）
   │  train_timt_sft.py（全参，8bit Adam / DeepSpeed ZeRO-3，flash-attn2，768px）
   ▼
6 个双语单模型 checkpoint（30K 混合 3 epochs，lr 3e-5）
   │  infer_timt.py（<answer> 提取 + 结构率检查，enable_thinking=False，greedy）
   ▼
eval_mmtit.py / eval_mit10m.py / eval_ocr30k.py（charBLEU/charChrF 顺序不变实现；COMET 可选）

═══════════ 目标② · MT3 式规则奖励 RL（Step 9，与①共用 15K 池与评测） ═══════════
15K×2 pool（全量，与①同池）──▶ torchrun --nproc_per_node=8 grpo_mt3_rule.py
   │  两基座 zero-start、全参 8×A6000 DDP + 8bit Adam；B=32×G=8；奖励=0.5·charBLEU+0.3·charChrF
   ▼  +0.2·METEOR+长度罚/解析罚；KL β=0.04；每 50 步 ckpt（留 2）+ 每 25 步 held-out 三闸早停
mt3_rule checkpoint（×2 基座）──▶ infer_timt.py（--variant direct）──▶ eval_mmtit/eval_mit10m/eval_ocr30k
（2K 子集 mt3_subset_2k.py 仅用于冒烟；正式训练不吃 2K）
```

**完整训练矩阵（8 次训练）**：

| 基座 | Direct SFT | SimpleCoT SFT | CPR SFT | MT3 式 RL |
|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | Step 6 | Step 6 | Step 6 | Step 9（`--base-key models.qwen3vl_4b`） |
| Qwen3.5-4B | Step 6 | Step 6 | Step 6 | Step 9（默认） |

四范式 assistant 目标（spec §2.3，逐字）：

| 变体 | assistant 目标 | 依据 |
|---|---|---|
| **Direct** | `{tgt_text}`（纯译文，无标签） | 论文 "only the final translation label" |
| **SimpleCoT** | `<think>{src_text}</think><answer>{tgt_text}</answer>` | 论文 "OCR 拼接、无显式推理痕迹"（重建假设，见 spec §2.3 注） |
| **CPR** | `<think><cognition>…</cognition><perception>…</perception><trans>…</trans></think><answer>{tgt_text}</answer>` | 论文 §4.2 逐字 |

评测口径（spec §3.3 统一提取器，跨基座同一套）：Direct 取全输出；SimpleCoT/CPR 取
`<answer>…</answer>`（回退：`</think>` 后缀 → 全输出并记告警）——对齐论文 §3.4
"only the final translation text is evaluated, excluding intermediate reasoning traces"。

---

## 1. 目录结构

```
paper2_repro_kit/
├── README.md                        # 本文件
├── kit_paths.py                     # 共用配置加载器（所有脚本读 configs/paths.yaml）
├── .gitignore                       # paths.yaml / ds_env.json / 产物 不入库
├── configs/
│   ├── paths.yaml.example           # 全部路径/模型名/环境名集中配置（复制为 paths.yaml 使用）
│   └── ds_env.json.example          # 链生成 API 凭据模板（仅重新生产链时需要；直接下载 HF 数据则不需要）
├── data/
│   ├── sample_trans_data.py         # 从原始 jsonl 采样 15K（seed 42 分层，自检断言 id 清单）
│   ├── trans_zhen_15k_ids.txt       # 51 上已建 ZH-EN 15K 的真实 id 清单（15,000 行）
│   ├── trans_enzh_15k_ids.txt       # 51 上已建 EN-ZH 15K 的真实 id 清单（15,000 行）
│   ├── gen_cpr_chain.py             # 三阶段 C-P-R 链生成（可选，仅重新生产时用；默认用 HF 已发布链）
│   ├── build_remaining_input.py     # （可选）链生成重试配方：pool 中尚未产链的行
│   ├── build_retry_input.py         # （可选）链生成重试配方：.dropped → 补产输入
│   └── mt3_subset_2k.py             # 目标②冒烟：从 15K pool 抽 2K 子集（600/600/800，seed 42）
├── train/
│   ├── render_sft_dataset.py        # canonical 链 → 6 变体 SFT 数据包（官方 chat_template）
│   ├── train_timt_sft.py            # 全参 SFT（8bit Adam + DeepSpeed，mm_token_type_ids）
│   ├── grpo_mt3_rule.py             # 目标②：MT3 式规则奖励 GRPO 生产脚本（全参 8 卡 DDP + 8bit Adam；torchrun）
│   ├── infer_timt.py                # MMTIT/MIT-10M/OCR30K 推理 + <answer> 提取 + 结构率
│   ├── ds_config_zero3.json         # DeepSpeed ZeRO-3 配置
│   └── smoke_driver.sh              # 每基座微步冒烟（等空卡排队 + §3.4 结构率验收）
├── eval/
│   ├── eval_mmtit.py                # MMTIT-Bench 中英两向 charBLEU/charChrF（顺序不变）
│   ├── eval_mit10m.py               # MIT-10M test（含 easy/medium/hard 分层）
│   └── eval_ocr30k.py               # OCRMT30K v2.0（中→英 3,449 张）
└── env/
    └── setup_env.sh                 # 训练+评测环境安装（pip 版本清单，与 51 实测一致）
```

---

## 2. 前置条件

- 服务器 59.77.5.51（port 2222，用户 zwr）：密码认证（见 §纪律）。
- 数据资产（全部已在机，只读复用）：
  | 资产 | 路径（见 configs/paths.yaml.example） |
  |---|---|
  | MIT-10M 原始 | `/home/zwr/sdb/Image2Text/dataset/raw_train/MIT-10M/{ZH-EN,EN-ZH}.jsonl` |
  | 已建 15K×2 | `/mnt/sdb/zwr/Image2Text/paper2_work/data/mit10m_{zhen,enzh}_15k.jsonl` |
  | MMTIT-Bench | `/home/zwr/data/mt_project/data/mmtit_bench/{annotation.jsonl,images/images/}` |
  | MIT-10M test ZH | `/mnt/sdb/zwr/Image2Text/paper2_work/data/mit10m_test_ZH.jsonl` + `mit10m_test_imgs/`（100 张已抽取） |
  | OCRMT30K v2.0 | `dataset/mc_tit/ocrmt30k_data/v2.0/after_proprecess/before_tok_bpe/`（test 3,449 张清单+干净参考译文）；图在 `dataset/OCRMT30K_hf/whole_image_v2.zip` |
  | 基座权重 | `/home/zwr/data/mt_project/models/{Qwen3-VL-4B-Instruct,Qwen3.5-4B}` |
- 环境：`qwen3vl_eval`（torch 2.7.1+cu126 / transformers 5.21.0 / peft / accelerate / bnb /
  flash-attn 2.8.3 已装；**deepspeed 未装**——ZeRO-3 前必须 `pip install deepspeed`，见 Step 1）；
  `comet_eval`（transformers 4.57.6 + unbabel-comet 2.2.7，COMET 专用）。
- flash API 凭据（**仅当需要重新生产 C-P-R 链时需要**，直接用 HF 已发布数据则不需要）：
  复制 `configs/ds_env.json.example` → `configs/ds_env.json` 填 key。
- 已发布数据（推荐直接用）：HF 数据集
  [quisso/timt_reproduction](https://huggingface.co/datasets/quisso/timt_reproduction)
  （trans_zhen_15k.jsonl / trans_enzh_15k.jsonl / cpr_chains_zhen.jsonl / cpr_chains_enzh.jsonl；
  图片按行内 `img` 字段从 gated 官方 MIT-10M 自取）。下载命令见 Step 3。

---

## 3. 分步命令（从零到出数字）

> 约定：`$KIT` = 套件在本机（51）上的路径；`WORK=/mnt/sdb/zwr/Image2Text/paper2_work`（自有目录）。
> 所有长任务先 `export TMPDIR=/mnt/sdb/zwr/tmp`（51 根分区 /tmp 100% 满的教训）。

### Step 0 · 部署套件 + 配置

```bash
# 在本地把套件文件夹 rsync 到 51 自有目录（勿改 51 上任何现有文件，只新增套件目录）
rsync -avz --exclude '.git' -e 'ssh -p 2222' \
    paper2_repro_kit/ zwr@59.77.5.51:/mnt/sdb/zwr/Image2Text/paper2_repro_kit/
# 51 上：
cd /mnt/sdb/zwr/Image2Text/paper2_repro_kit
cp configs/paths.yaml.example configs/paths.yaml        # 按实况核对（缺省值即 51 真实路径）
cp configs/ds_env.json.example configs/ds_env.json      # 可选：仅重新生产链时需要（文件已被 .gitignore 排除）
chmod 600 configs/ds_env.json
mkdir -p /mnt/sdb/zwr/tmp && export TMPDIR=/mnt/sdb/zwr/tmp
```

### Step 1 · 环境（缺什么装什么）

```bash
bash env/setup_env.sh   # 建 qwen3vl_eval + comet_eval；51 已有则只补 deepspeed
# 51 实况（2026-12-07 核验）：qwen3vl_eval 已具备 torch 2.7.1+cu126 / transformers 5.21.0 /
# peft / accelerate / bitsandbytes / flash-attn；仅缺 deepspeed：
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/pip install deepspeed==0.16.4
# 自检：
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python -c 'import torch,transformers,flash_attn,bitsandbytes,deepspeed;print("env OK")'
```

### Step 2 · 数据采样复现与自检（0 GPU，~1 分钟）

用套件脚本从原始 jsonl 复现 15K×2，并与已导出 id 清单逐位断言（含顺序）：

```bash
cd $KIT
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python data/sample_trans_data.py \
    --jsonl-key data.mit10m_raw_zh_en \
    --check-ids data/trans_zhen_15k_ids.txt \
    --out $WORK/data/mit10m_zhen_15k_repro.jsonl
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python data/sample_trans_data.py \
    --jsonl-key data.mit10m_raw_en_zh --filter-split train \
    --check-ids data/trans_enzh_15k_ids.txt \
    --out $WORK/data/mit10m_enzh_15k_repro.jsonl
# 期望输出两行 [check-ids] PASS。2026-12-07 已在 51 上实测与 J0 已建文件逐位一致（python 3.10.12）。
# 注意：random.sample 结果依赖 Python 版本；自检失败先用 51 系统 python3（3.10.12）复跑。
# 日常直接复用已建文件：$WORK/data/mit10m_{zhen,enzh}_15k.jsonl（与 repro 输出同 id 集）。
# 或从 HF 下载（与已建文件同 id 集）：见 Step 3。
```

### Step 3 · 获取 C-P-R 链数据（0 GPU，推荐：从 HF 直接下载）

**已发布的成品数据**（推荐，无需 flash API 成本）：
- HF 数据集 [quisso/timt_reproduction](https://huggingface.co/datasets/quisso/timt_reproduction)；
- 文件：`trans_zhen_15k.jsonl` / `trans_enzh_15k.jsonl`（池，Direct/SimpleCoT 用）、
  `cpr_chains_zhen.jsonl` / `cpr_chains_enzh.jsonl`（CPR 用；覆盖率 ZH-EN 14,487 / EN-ZH 14,925）。

```bash
cd $KIT
HF_ENDPOINT=https://hf-mirror.com HF_TOKEN=$(cat ~/.cache/huggingface/token) \
  /home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/hf download quisso/timt_reproduction \
  --repo-type dataset --local-dir $WORK/data/hf_timt_repro
ln -sf $WORK/data/hf_timt_repro/trans_zhen_15k.jsonl $WORK/data/mit10m_zhen_15k.jsonl
ln -sf $WORK/data/hf_timt_repro/trans_enzh_15k.jsonl $WORK/data/mit10m_enzh_15k.jsonl
ln -sf $WORK/data/hf_timt_repro/cpr_chains_zhen.jsonl $WORK/data/mit10m_cpr_zhen_all.jsonl
ln -sf $WORK/data/hf_timt_repro/cpr_chains_enzh.jsonl $WORK/data/mit10m_cpr_enzh_all.jsonl
# 链行字段: {id, img, src_lang, tgt_lang, difficulty, cate_id, src_text, tgt_text,
#            cognition, perception, trans}（canonical，spec §2.4）
# 注意：HF 版本的行内图片字段为 "img"（MIT-10M 官方相对路径），渲染脚本已兼容 img/img_path 双字段，
#       但 51 本地必须先把相对路径解析成可打开的本地路径（见 Step 4 的 img 前缀说明）。
```

> **图片路径说明**：HF 发布的 `img` 是 MIT-10M 官方相对路径（如 `zh/05/ce/zh_10873677.jpg`）。
> 在 51 上渲染/训练前需映射到本地解压目录（51 解压图在
> `/home/zwr/sdb/Image2Text/dataset/raw_train/MIT-10M/images/{zh,en}/`，平铺文件名）。
> 渲染脚本的 `--img-prefix` 参数完成该映射（先试 prefix+原路径，再试 prefix+首段目录+文件名）；
> Step 4 命令已带该参数。

### Step 3 附录 · 重新生产 C-P-R 链（可选，flash API，成本 ≈ 90K 调用 / 150–450 元）

三阶段管线（spec §2.2，论文 Fig.3 同构）：Step1 仅图像→`<cognition>`（禁读字）→
Step2 图像+OCR+cognition→`<perception>`（必须对齐 OCR）→ Step3 图像+OCR+译文→`<trans>`。
四道闸口（G1）：三段非空无残留 / perception 转写召回 ≥0.7 / cognition 禁读字
（ZH 源文字符 LCS≥5 或汉字≥8；EN 源文词级 LCS≥4）/ 失败重试 1 次仍败丢弃（目标 <5%）。

```bash
cd $KIT
# 3a. 试产 500（G1 前哨：数小时）→ 人工抽检 20 条（链合理/阶段隔离/perception 忠实 OCR）
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python data/gen_cpr_chain.py \
    --in $WORK/data/mit10m_zhen_15k.jsonl \
    --out $WORK/data/cpr_trial500.jsonl --limit 500 --concurrency 12
# 3b. 全量 ZH-EN（排除已产）+ EN-ZH（可并行两个终端）
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python data/build_remaining_input.py \
    $WORK/data/mit10m_zhen_15k.jsonl $WORK/data/cpr_trial500.jsonl $WORK/data/zhen_remaining.jsonl
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python data/gen_cpr_chain.py \
    --in $WORK/data/zhen_remaining.jsonl --out $WORK/data/cpr_zhen_rest.jsonl --concurrency 12
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python data/gen_cpr_chain.py \
    --in $WORK/data/mit10m_enzh_15k.jsonl --out $WORK/data/cpr_enzh.jsonl --concurrency 12
# 3c. 重试配方（用 .dropped 反查 pool 补产；可迭代到丢弃率 <5%）
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python data/build_retry_input.py \
    $WORK/data/mit10m_zhen_15k.jsonl $WORK/data/cpr_zhen_rest.jsonl.dropped $WORK/data/zhen_retry_in.jsonl
/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python data/gen_cpr_chain.py \
    --in $WORK/data/zhen_retry_in.jsonl --out $WORK/data/cpr_zhen_retry.jsonl --concurrency 12
# 3d. 合并（ZH / EN-ZH 同理）
cat $WORK/data/cpr_trial500.jsonl $WORK/data/cpr_zhen_rest.jsonl $WORK/data/cpr_zhen_retry.jsonl \
    > $WORK/data/mit10m_cpr_zhen_all.jsonl
cat $WORK/data/cpr_enzh.jsonl $WORK/data/cpr_enzh_retry.jsonl \
    > $WORK/data/mit10m_cpr_enzh_all.jsonl
# 链行字段: {id, img_path, src_lang, tgt_lang, difficulty, cate_id, src_text, tgt_text,
#            cognition, perception, trans}（canonical，spec §2.4）
```

> **51 链生产状态（2026-12-07，已冻结并发布 HF）**：ZH-EN 14,487 / EN-ZH 14,925（闸口失败
> 的硬样本已省略）。旧批次链行 `img_path=None` 的 bug 只影响 51 历史产物；HF 发布版已修复并带
> 官方相对 `img` 字段。数据泄漏纪律：全部数据只来自 MIT-10M train 分片，MMTIT/MIT-10M test/
> PATIMT test 的任何图绝不进入。

### Step 4 · 渲染 6 个 SFT 数据包（0 GPU）

同一份 canonical 链文件 → 每基座官方 `apply_chat_template(tokenize=False, add_generation_prompt=True,
enable_thinking=False)` 渲染；Direct/SimpleCoT/CPR 只差目标文本、样本完全同源（spec §2.4/§3）：

```bash
cd $KIT
PY=/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python
for B in qwen3vl_4b qwen35_4b; do
  for V in direct simplecot cpr; do
    $PY train/render_sft_dataset.py \
        --chains $WORK/data/mit10m_cpr_zhen_all.jsonl \
        --pool $WORK/data/mit10m_zhen_15k.jsonl \
        --img-prefix /home/zwr/sdb/Image2Text/dataset/raw_train/MIT-10M/images \
        --base-key models.$B --variant $V \
        --out $WORK/data/sft_${B}_${V}_zhen.jsonl
    $PY train/render_sft_dataset.py \
        --chains $WORK/data/mit10m_cpr_enzh_all.jsonl \
        --pool $WORK/data/mit10m_enzh_15k.jsonl \
        --img-prefix /home/zwr/sdb/Image2Text/dataset/raw_train/MIT-10M/images \
        --base-key models.$B --variant $V \
        --out $WORK/data/sft_${B}_${V}_enzh.jsonl
  done
done
# 每行: {id, img_path, prompt_text, answer, variant, src_lang, tgt_lang}
```

### Step 5 · 每基座微步冒烟（1 卡，spec §3.4 验收，SFT 前必过）

`smoke_driver.sh` 自动等空卡、顺序跑 qwen35_cpr → qwen35_direct → qwen3vl_cpr（每项 50 步 +
20 条结构检查，断点可重入）。验收判据已写死在脚本里：

| 冒烟 | 判据 |
|---|---|
| CPR | `<think>…</think><answer>…</answer>` 结构率 ≥95%（think_rate）且 `<answer>` 提取 ≥98%（answer_rate） |
| Direct | `<think>` 泄漏率 ≤5% |
| 全部 | `enable_thinking=False` 下无原生 `...` 包装；训练日志含 "SFT DONE" |

```bash
cd $WORK
nohup bash $KIT/train/smoke_driver.sh > logs/smoke_driver.out 2>&1 &
# 日志：logs/smoke_driver.log；state：logs/smoke_driver.state；各冒烟明细：logs/smoke_<name>.log
```

### Step 6 · 全量 SFT（**8×A6000 ZeRO-3**；6 变体串行；目标机无共享约束时可省 watcher）

超参对齐论文（全参、3 epochs、lr 3e-5、报最终 checkpoint）+ 8×A6000 放大版约束
（**2.34M px²、全局 batch 128 = 每卡 4 × accum 4 × 8 卡**、grad ckpt、flash-attn2、
warmup 3%、cosine、每 200 步存点 + resume 开关）：

```bash
cd $KIT
export TMPDIR=/tmp            # 8 卡机一般根分区充裕；若 /tmp 满则改到本地大分区
# 每个变体一条（双语 30K 单模型 = ZH+EN 两个渲染包一起喂）：
deepspeed --num_gpus 8 train/train_timt_sft.py --base-key models.qwen35_4b \
    --train $WORK/data/sft_qwen35_4b_cpr_zhen.jsonl $WORK/data/sft_qwen35_4b_cpr_enzh.jsonl \
    --variant cpr --out $WORK/models/timt_sft/qwen35_cpr \
    --epochs 3 --lr 3e-5 --batch 4 --accum 4 --size-longest 2457600 \
    --deepspeed train/ds_config_zero3.json --save-steps 200 \
    > $WORK/logs/train_qwen35_cpr.log 2>&1
# 队列顺序：qwen35_4b×3 → qwen3vl_4b×3（对应 spec §4 矩阵，全部必做）
# 预估：每变体 30K×3ep、全局 batch 128 ≈ 4–6 小时；6 变体串行 ≈ 1–1.5 天。
# lr 说明：默认 3e-5 对齐论文；若 batch 128 下收敛偏慢，可试 5e-5（--lr 5e-5）。
# ZeRO 说明：默认 ZeRO-3；显存实测宽裕时可把 ds_config 的 "stage": 3 改 2 提速。
# 单卡/冒烟命令见 Step 5（batch2/accum2、--size-longest 589824，仅 50 步冒烟用）。
```

### Step 7 · 推理（1 卡/模型；MMTIT ≈ 3–6h、MIT-10M ≈ 10–20min、OCR30K ≈ 2–4h；px 默认 2.34M 与训练一致，勿改）

```bash
cd $KIT
PY=/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python
MOD=$WORK/models/timt_sft/qwen35_cpr; VAR=cpr
# 7a. MMTIT 两向（论文 Fig-1 prompt，greedy，enable_thinking=False）
for D in other2zh other2en; do
  $PY train/infer_timt.py --model $MOD --variant $VAR --mode mmtit --direction $D \
      --out $WORK/preds/mmtit_qwen35_cpr_$D.jsonl
done
# 7b. MIT-10M test ZH→EN 100 条（EN→ZH 需先解决 EN 测试图，见 §6 风险 R1）
$PY train/infer_timt.py --model $MOD --variant $VAR --mode mit10m \
    --src-lang ZH --tgt-lang EN --out $WORK/preds/mit_zhen_qwen35_cpr.jsonl
# 7c. OCRMT30K（先只抽取 3,449 张 test 图，勿整包 30K 解压）
python3 - <<'PY'
import zipfile
names = [l.strip() for l in open("/mnt/sdb/zwr/Image2Text/dataset/mc_tit/ocrmt30k_data/v2.0/after_proprecess/before_tok_bpe/image_test.txt")]
out = "/mnt/sdb/zwr/Image2Text/paper2_work/data/ocrmt30k_test_imgs"
z = zipfile.ZipFile("/mnt/sdb/zwr/Image2Text/dataset/OCRMT30K_hf/whole_image_v2.zip")
for n in names:
    z.extract(f"whole_image_v2/{n}", out)
print("extracted", len(names))
PY
# 把 paths.yaml 的 data.ocrmt30k_images_dir 设为
#   /mnt/sdb/zwr/Image2Text/paper2_work/data/ocrmt30k_test_imgs/whole_image_v2
$PY train/infer_timt.py --model $MOD --variant $VAR --mode ocr30k \
    --out $WORK/preds/ocr30k_qwen35_cpr.jsonl
# Direct 变体 --variant direct；输出行 {id, pred, raw, variant, mode}，pred 即计分译文
```

### Step 8 · 评测（charBLEU/charChrF 主指标；COMET 可选，需 comet_eval 环境）

```bash
cd $KIT
PY=/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python
CPY=/home/zwr/data/anaconda3/envs/comet_eval/bin/python
# 8a. MMTIT（--selftest 当场验证顺序不变性）
$PY eval/eval_mmtit.py --pred $WORK/preds/mmtit_qwen35_cpr_other2zh.jsonl \
    --direction other2zh --selftest
$PY eval/eval_mmtit.py --pred $WORK/preds/mmtit_qwen35_cpr_other2en.jsonl \
    --direction other2en --selftest
# 8b. MIT-10M（含 easy/medium/hard 分层）
$PY eval/eval_mit10m.py --pred $WORK/preds/mit_zhen_qwen35_cpr.jsonl \
    --src-lang ZH --tgt-lang EN --selftest
# 8c. OCRMT30K
$PY eval/eval_ocr30k.py --pred $WORK/preds/ocr30k_qwen35_cpr.jsonl --selftest
# 8d. 同一文件加 COMET 列（wmt22-comet-da，必须 comet_eval 环境；训练 env 5.21 与 comet 不兼容）
$CPY eval/eval_mmtit.py --pred $WORK/preds/mmtit_qwen35_cpr_other2zh.jsonl \
    --direction other2zh --comet
```

**结果落位口径**（plan §4.3 / spec §4）：主指标 COMET + charBLEU/charChrF；
对比行 = 零样本 → Direct → SimpleCoT → CPR 同数据同基座算 delta；论文官方数字仅作 †† 参考行
（基座+数据均不同，脚注声明）。

### Step 9 · MT3 式规则奖励 RL（目标②，plan §5；**全量 15K/30K，8 卡全参**）

口径声明（plan §2/§5.1）：MT3 官方**未开源**代码/权重/15K 选取 → 训练数据自选（**完整 15K
池**，与①完全同池；可双语 30K）+ 奖励权重自定（0.5/0.3/0.2），脚注声明。zero-start =
Qwen3.5-4B / Qwen3-VL-4B Instruct 裸基座（论文用 Qwen2.5-VL-7B；按 12-03 定稿用自家基座）。
奖励：`r = 0.5·charBLEU/100 + 0.3·charChrF/100 + 0.2·METEOR − 0.001·len − 长度罚`
（|len_hyp−len_ref|/len_ref > 0.3 → −0.2；空译文 −0.3）。**正式训练 = 全参 + 8bit Adam +
8×A6000 DDP**（`grpo_mt3_rule.py`，torchrun 启动，单卡/多卡同一入口）；评测用
`infer_timt.py --variant direct`（MT3 输出为纯译文，无 `<answer>` 标签）。

```bash
cd $KIT
PY=/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python
export TMPDIR=/mnt/sdb/zwr/tmp          # 51 冒烟时用；8 卡目标机根分区充裕可省
# 9a. 冒烟（8–16 步，0.5 天，基座即正式基座；判据：mean_r 随步数上升 + held-out charBLEU 无崩塌；
#     用 2K 子集 + LoRA 只为压缩冒烟成本，正式跑不吃 2K）
$PY data/mt3_subset_2k.py --pool-key data.trans_zhen_15k \
    --out $WORK/data/mt3_rl_zhen_2k.jsonl
$PY train/grpo_mt3_rule.py --lora --steps 8 --B 2 --G 2 --ckpt-every 4 --eval-every 4 \
    --data $WORK/data/mt3_rl_zhen_2k.jsonl --out $WORK/models/mt3_rule_smoke
# 9b. 正式 · Qwen3.5-4B · ZH-EN 15K 全量（B=32×G=8 → 469 步 ≈ 3.5–4 天；默认全参+8bit Adam）
torchrun --nproc_per_node=8 train/grpo_mt3_rule.py \
    --data $WORK/data/mit10m_zhen_15k.jsonl \
    --out $WORK/models/mt3_rule_qwen35_zhen --B 32 --G 8
# 9c. 正式 · Qwen3-VL-4B · ZH-EN 15K（矩阵第二列，其余参数完全一致）
torchrun --nproc_per_node=8 train/grpo_mt3_rule.py \
    --base-key models.qwen3vl_4b --data $WORK/data/mit10m_zhen_15k.jsonl \
    --out $WORK/models/mt3_rule_qwen3vl_zhen --B 32 --G 8
# 9d.（可选）双语 30K 单模型（两个 pool 一起喂 → 938 步 ≈ 7–8 天；src_lang 自动选 task 文案）
torchrun --nproc_per_node=8 train/grpo_mt3_rule.py \
    --data $WORK/data/mit10m_zhen_15k.jsonl $WORK/data/mit10m_enzh_15k.jsonl \
    --out $WORK/models/mt3_rule_30k --B 32 --G 8
# 9e. 评测（与①完全同一套；对齐 MT3 表：ZH-EN 文献行 BLEU 20.31 / chrF++ 44.42 / METEOR 43.99）
$PY train/infer_timt.py --model $WORK/models/mt3_rule_qwen35_zhen_final --variant direct \
    --mode mit10m --src-lang ZH --tgt-lang EN --out $WORK/preds/mit_zhen_mt3.jsonl
$PY eval/eval_mit10m.py --pred $WORK/preds/mit_zhen_mt3.jsonl --src-lang ZH --tgt-lang EN --selftest
$PY eval/eval_ocr30k.py --pred $WORK/preds/ocr30k_mt3.jsonl --selftest   # OOD 行
# 结果落位：表 A/C 的"MT3 式 RL"复现行（两基座各一行）；与 CPR-SFT 复现行 head-to-head（同池同基座）
```

> 完整训练矩阵 = **2 基座 × 4 变体 = 8 次训练**：{Qwen3-VL-4B, Qwen3.5-4B} ×
> {Direct, SimpleCoT, CPR（Step 6 SFT）+ MT3-RL（Step 9）}。断点续训 `--resume`；
> ckpt 每 50 步自动保留最近 2 个；held-out 三闸早停每 25 步（计划 §5.1 的 10/20 可按实况用
> `--ckpt-every/--eval-every` 调回）。时间账与显存预算见 §4。

---

## 4. GPU 需求与实测步时（教训内建）

- **单卡全参 4B 的教训**：batch=1、accum=16、768px 时 ≈ **130s/步**（参考实现无
  causal-conv1d/flash-linear-attention 内核）；按 30K×3ep/eff32 ≈ 2,813 步折算单卡 ≈ **4 天+/次**，
  6 次 ≈ 25 天+ —— 不可行。参考点：judge LoRA SFT（无内核）≈ 85s/步。
- **推荐：8×A6000 ZeRO-3**（`train/ds_config_zero3.json`）+ flash-attn2 + grad ckpt +
  **batch4×accum4×8 卡（全局 batch 128）+ 2.34M px²** → 预估 2–6s/步 → 每变体 ≈ **4–6 小时**，
  6 变体串行 ≈ **1–1.5 天**。显存偏紧则 batch2×accum8（全局仍 128）。
- **单卡/冒烟配置**（仅 Step 5 的 50 步结构率验证）：batch2×accum2、`--size-longest 589824`。
- **MT3 式 RL 时间账**（目标②，8 卡 DDP，实测折算）：4B 单遍 rollout ≈ 18–20s。每 rank 32 次
  rollout（B=32×G=8）≈ **10–11 分钟/步** → 15K/32 ≈ 469 步 ≈ **3.5–4 天/方向/基座**；
  B=16×G=8（313 步）≈ 2–3 天。两基座各跑 ZH-EN ≈ 7–8 天；双语 30K 单模型（938 步）≈ 7–8 天/基座。
  显存预算：policy 8.8 + grads 8.8 + 8bit 状态 8.8 + ref 8.8 ≈ 35GB + 激活（grad ckpt）→ 48G
  单卡全参可容。**B=32×G=16 每步 4–5h 的教训勿踩**（11-19 实测）；冒烟 B=2×G=2 ≈ 1–2 分钟/步。
- **空卡纪律**（共享机铁律，沿用实验记录）：动手前 `nvidia-smi` 双层确认（显存 <1000MiB **且**无
  compute 进程）；只用空卡；**绝不打断/杀死他人进程，只允许终止自己发起的进程**；51 GPU7 已掉卡
  勿调度；只写 `$WORK` 等自有目录。长任务一律 nohup + 日志；每 200 步存点 + `--resume` 断点续训。
  **自有机/独占机可忽略本条的排队等待**。
- **TMPDIR**：51 根分区 /tmp 100% 满 → 51 上所有任务先 `export TMPDIR=/mnt/sdb/zwr/tmp`；
  8 卡目标机如根分区充裕用默认即可。
- 中断/过拟合预案：val loss 发散降 2 epochs 并记录；双语互扰退分方向双模型（spec R16，W2 末
  500 步对照定案）。

---

## 5. 已知坑列表（全部写进脚本/文档，勿踩）

1. **transformers 5.21 静默忽略 `size={"longest_edge":…}` kwarg** → 一律
   `processor.image_processor.size = {...}` 属性赋值，并看 `[budget-probe] pixel_values` 形状确认生效。
2. **Qwen3.5 训练需 `mm_token_type_ids`**：由 processor 生成（collate 里答案段置 0），且
   `labels.masked_fill(mm_token_type_ids == 1, -100)` 掩掉图像 token；Qwen3-VL-4B 无此字段时
   collate 自动退化为全 0。
3. **collate 拼接的 BOS 陷阱**：answer 单独 tokenize 会带第二个 BOS，collate 已剥掉（见
   train_timt_sft.py 注释）；不要"优化"掉这行。
4. **flash-attn**：训练 `attn_implementation="flash_attention_2"`（51 已装 2.8.3，失败自动回退
   sdpa 并在日志告警）；`gradient_checkpointing` 必须同时 `use_cache=False`（GRPO 血泪，SFT 同防）。
5. **transformers 5.21 弃用参数**：`evaluation_strategy` → `eval_strategy`（脚本已用新名）；
   训练模板 `enable_thinking=False` 传参失败会自动回退无参版本（日志可见）。
6. **sacrebleu `tokenize="zh"` 顺序依赖 bug**（同批正序 61.09 vs 倒序 9.30）→ 一律用套件内
   charBLEU/charChrF 自实现（每个 eval 脚本带 `--selftest` 当场验证正序=乱序）。
7. **COMET 与 transformers 5.21 不兼容**（xlmr `expected 3, got 2`）→ COMET 必须用
   `comet_eval` 环境（transformers 4.57.6），主指标 charBLEU/charChrF 任意 python 可跑。
8. **deepspeed 未随 qwen3vl_eval 装**（2026-12-07 核验）→ ZeRO-3 前 `pip install deepspeed==0.16.4`。
9. **推理 `enable_thinking=False`**：两基座均为 Qwen3 系 hybrid-thinking；复现训练不用原生
   thinking（链作为普通 assistant 文本训练，spec §3.1），推理关原生包装、靠习得输出标签。
10. **51 老批次链行 `img_path=None`**（12-06 前 bug）→ 渲染必须 `--pool` 按 id 回填（Step 4）。
11. **OCRMT30K 参考译文**要用 `before_tok_bpe/ocr_en_test.txt`（干净版）；`after_tok_bpe` 的是
    BPE 小写文本（含 `@@`），勿用。
12. **MIT-10M test 图片**：jsonl 的 img 是相对路径；套件 infer 先试 `<imgdir>/相对路径` 再回退
    `<imgdir>/<basename>`（51 上 100 张 zh 图是平铺目录）。
13. **Python 版本与采样一致性**：`random.sample` 结果依赖解释器版本；id 自检失败时用 51 系统
    python3（3.10.12）复跑（建库同版，已实测逐位一致）。
14. **METEOR 依赖 nltk+wordnet**：51 的 qwen3vl_eval 未装 nltk（2026-12-11 核验）→
    `pip install nltk==3.9.1 && python -m nltk.downloader wordnet omw-1.4`；下载失败时
    `grpo_mt3_rule.py` 自动把 METEOR 权重重归一化到 charBLEU/charChrF（奖励公式变化须在论文脚注声明）。
15. **GRPO 老坑**（grpo_mt3_rule.py 已内置防御）：`gradient_checkpointing` 必须同时
    `use_cache=False`；rollout 用 `policy.eval()+no_grad`、logprob 才开 grad；KL 锚定冻结基座；
    ref 与 policy 各占一份显存（4B bf16 ≈ 8.8GB×2）。

---

## 6. 未解决风险 / 待用户事项（继承 plan 风险表）

- **R1 EN-ZH 评测被卡**：MIT-10M en.zip 分卷自 11-04 停滞 → EN-ZH 测试图不可用。EN test jsonl
  可从 HF gated 下（hf-mirror，token 在 51 `~/.cache/huggingface/token`）：
  `HF_ENDPOINT=https://hf-mirror.com HF_TOKEN=$(cat ~/.cache/huggingface/token) \
   hf download liboaccn/MIT-10M test/EN.jsonl --local-dir $WORK/data/mit10m_test_en`；
  但图片仍需用户恢复 en.zip 或另取源。**ZH-EN 方向先行不受影响**。
- **R2/R3 GPU 掉卡/他人占卡**：每 200 步存点 + resume；夜间/周末窗口排队；watcher 模式见
  smoke_driver.sh 的 find_free_gpu 实现。
- **R14 SimpleCoT 为重建假设**：论文补充材料不可达，开工前请对照论文图 2/补充材料复核（spec §2.3）。
- **R17 基座差异**：论文在 Qwen2.5-VL-3B/7B 上报分；我们只在自家 4B 基座算同数据 delta，官方
  数字标 †† 并在论文脚注声明。
- **R18 MT3 不可比性（目标②）**：MT3 官方代码/权重/15K 选取/奖励权重均未披露（plan §2 已核验）→
  我们的"MT3 式 RL"行 = 全量 15K 同池 + 自定奖励权重 + 自家基座，文献行（ZH-EN 20.31/44.42/43.99）
  标 †；论文脚注声明三处差异。与 CPR-SFT 复现行的 head-to-head 不受影响（同池同基座）。

---

## 7. 验证状态（本套件每项命令的验证等级）

| 项 | 语法检查 | 干跑/自检 | 实测（51 上） | 说明 |
|---|---|---|---|---|
| sample_trans_data.py | py_compile ✓ | 本地合成数据全流程 ✓ | **id 复现逐位一致 ✓**（2026-12-07 实测） | 纯 stdlib |
| gen_cpr_chain.py | py_compile ✓ | 闸口函数单测 + 双端点解析 ✓ | J1/J1b 版已产 14,223+11,008 条 ✓（本套件仅加 config/端点层） | API 调用本身未在套件内重跑 |
| build_{remaining,retry}_input.py | py_compile ✓ | 本地合成数据 ✓ | 51 上同款已用于补产 ✓ | |
| render_sft_dataset.py | py_compile ✓ | 合成数据全流程（fake processor：`--pool` 回填 / cpr 缺链跳过 / 三变体目标文本）✓ | 51 版渲染过 6 个 trial 包 ✓；`--pool` 回填为新增，待实跑 | 依赖 transformers |
| train_timt_sft.py | py_compile ✓ | --help stub（argparse/配置默认值）✓ | **未实跑**（0 空卡）；collate 修改（BOS 剥离 + mask）为新增 | 依赖 GPU |
| infer_timt.py | py_compile ✓ | --help stub + extract_answer 四通道单测 ✓ | 51 版（mmtit 模式）已跑通 20 条冒烟 ✓；ocr30k/mit10m 图片解析为新增 | |
| smoke_driver.sh | bash -n ✓ | 结构率判定 awk 单测 ✓ | 51 v2 版驻留待空卡；本套件版（读 paths.yaml）未实跑 | |
| eval_{mmtit,mit10m,ocr30k}.py | py_compile ✓ | 合成数据全流程 + --selftest PASS ✓ | charBLEU/charChrF 函数与 51 既有实现逐字一致（已在 51 实测顺序不变） | |
| mt3_subset_2k.py | py_compile ✓ | 本地合成池全流程（600/600/800 分层/配额自检）✓ | 51 实跑未做（仅冒烟用；正式训练用全量 15K） | 纯 stdlib |
| grpo_mt3_rule.py | py_compile ✓ | --help stub + rule_reward 单测（完美/空/长度罚/METEOR 降级重归一化）+ 三闸早停推演 + split_work/sample_prompt_indices 分片单测 ✓ | **训练未实跑**（含 8 卡 DDP 路径）；管线 fork 自 51 验证过的 grpo_run.py（encode/logprob/advantage 同款） | 依赖 GPU；METEOR 需 nltk |
| setup_env.sh | bash -n ✓ | — | 51 环境已存在（deepspeed/nltk 除外），脚本本身未在 51 执行 | 安装动作未验证 |
| ds_config_zero3.json | json 校验 ✓ | — | **ZeRO-3 全量训练未实跑**（0 空卡） | |

**未验证项清单**（如实报给 lead）：
1. `train_timt_sft.py` 全量/冒烟训练实跑（含 8bit Adam、ZeRO-3、DeepSpeed 注入）——51 无空卡；
2. `deepspeed==0.16.4` 在 qwen3vl_eval 的安装与 HF 注入行为；
3. `render_sft_dataset.py --pool`/`--img-prefix` 回填路径（新增功能）；
4. `infer_timt.py` 的 ocr30k / mit10m 图片解析路径（新增功能）；
5. 套件版 smoke_driver.sh 的 51 实跑与结构率验收；
6. 链生成 API 调用在套件内端到端重跑（凭据未写入套件，需用户填 ds_env.json 后执行）；
7. MMTIT/MIT-10M/OCR30K 全量评测与 COMET 全量（comet_eval 环境已核验存在）；
8. **`grpo_mt3_rule.py` 训练实跑**（单卡冒烟与 8 卡 DDP 全参路径、held-out 三闸早停；
   DDP 分片/采样/梯度归约逻辑已本地单测，但未在 GPU 上端到端跑）；
9. `mt3_subset_2k.py` 的 51 实跑（仅冒烟用途，不阻塞正式训练）；
10. nltk/wordnet 在 qwen3vl_eval 的安装与 METEOR 全量（缺省降级分支已单测）。

---

## 8. 上 git 纪律

- `configs/paths.yaml` 与 `configs/ds_env.json` 已被 .gitignore 排除；仓库中只有 `*.example`
  （无任何密钥/密码/token，服务器路径属可公开信息）。
- 提交前自查：`grep -riE 'sk-[A-Za-z0-9]{8,}|api_key.{0,6}"sk-|password|passwd' . --exclude-dir=.git`
  应为空（configs/ds_env.json.example 中的 `sk-REPLACE_ME` 为占位符属正常）；服务器登录密码等
  任何真实凭据一律不得出现在仓库内。
- `data/trans_*_15k_ids.txt` 是刻意入库的"编号 list"交付物（本任务要求）。

---

## 附录 A · 与规格书/计划的对应

| 套件文件 | 对应 spec/plan 条目 |
|---|---|
| data/sample_trans_data.py | spec §2.1、plan §4.1（15K 池） |
| data/gen_cpr_chain.py | spec §2.2（三阶段管线+四道闸口 G1）、plan §4.1 步骤 2 |
| train/render_sft_dataset.py | spec §2.3/§2.4/§3.1-3.2（四范式+基座格式统一层） |
| train/train_timt_sft.py | spec §3.2/§4、plan §4.2（全参、3ep、lr 3e-5、768px、ZeRO-3） |
| train/infer_timt.py | spec §3.3（统一提取器）、plan §4.3（Fig-1 prompt、greedy、enable_thinking=False） |
| train/smoke_driver.sh | spec §3.4（每基座冒烟验收判据） |
| eval/*.py | plan §4.3（MMTIT 主评测 + MIT-10M 次评测 + OCR30K OOD）、实验记录 charBLEU 纪律 |
| data/mt3_subset_2k.py | plan §5.1（目标②冒烟用 2K 子集 600/600/800，seed 42） |
| train/grpo_mt3_rule.py | plan §5（目标②生产：全量 15K/30K、规则奖励 GRPO、全参 8 卡 DDP + 8bit Adam、B=32×G=8、KL β=0.04、三闸早停）、实验记录 ⑫⑬㉓ 教训 |
| env/setup_env.sh | 实验记录 §1.1（qwen3vl_eval / comet_eval 版本事实）+ nltk/METEOR |
