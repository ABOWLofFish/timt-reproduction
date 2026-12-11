#!/usr/bin/env bash
# setup_env.sh — TIMT 复现套件环境安装（训练+推理 env 与 COMET 专用 env）。
#
# 版本清单对齐 51 机已实测的 qwen3vl_eval / comet_eval 两个环境
# （torch 2.7.1+cu126 / transformers 5.21.0 训练侧；transformers 4.57.6 + unbabel-comet 2.2.7 COMET 侧）。
# 教训内置：
#   1) transformers 5.21 与 comet 的 xlmr 不兼容 → COMET 必须独立环境（comet_eval）；
#   2) pip 装包加 --only-binary :all:（pandas 源码构建在 50 机上失败过）；
#   3) deepspeed 需要编译（ninja 已在）；flash-attn 优先 pip 预编译 wheel，失败再源码构建
#      （51 上是 conda 用户级 nvcc-12 构建）。
#
# 用法（在 51 机上，conda 可用）：
#   bash env/setup_env.sh
# 环境变量可覆盖：CONDA=conda、ENV_TRAIN=qwen3vl_eval、ENV_COMET=comet_eval、PY_VER=3.11
set -eu

CONDA="${CONDA:-conda}"
ENV_TRAIN="${ENV_TRAIN:-qwen3vl_eval}"
ENV_COMET="${ENV_COMET:-comet_eval}"
PY_VER="${PY_VER:-3.11}"

PIP_BIN="--only-binary :all:"

echo "=== [1/3] 训练/推理环境 ${ENV_TRAIN}（python ${PY_VER}） ==="
if ! $CONDA env list | grep -q "^${ENV_TRAIN} "; then
  $CONDA create -y -n "$ENV_TRAIN" python="$PY_VER"
fi
TRAIN_PY=$($CONDA run -n "$ENV_TRAIN" which python)

$TRAIN_PY -m pip install --upgrade pip
# torch 2.7.1 + cu126（与 51 实测一致）
$TRAIN_PY -m pip install $PIP_BIN torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu126
# 核心框架（版本 = 51 实测值）
$TRAIN_PY -m pip install $PIP_BIN \
    transformers==5.21.0 \
    peft==0.21.3 \
    accelerate==1.15.0 \
    bitsandbytes==0.50.2 \
    datasets==5.2.0 \
    pyyaml==6.0.3 \
    pillow==13.0.0 \
    numpy==2.4.6
# flash-attn：优先预编译 wheel（cu126 有 2.8.x wheel）；失败则源码构建（需 nvcc + ninja）
$TRAIN_PY -m pip install $PIP_BIN flash-attn==2.8.3.post2 || {
  echo "[WARN] flash-attn 预编译 wheel 不可用，改源码构建（需 nvcc；51 用 conda 用户级 nvcc-12）"
  MAX_JOBS=8 $TRAIN_PY -m pip install $PIP_BIN flash-attn==2.8.3.post2 --no-binary :all:
}
# deepspeed：注意 51 的 qwen3vl_eval 尚未装（其他 env 有），ZeRO-3 全量训练前必须装
$TRAIN_PY -m pip install $PIP_BIN deepspeed==0.16.4
# MT3 式 RL（train/grpo_mt3_rule.py）的 METEOR 分量需要 nltk + wordnet（51 的 qwen3vl_eval 未装）
$TRAIN_PY -m pip install $PIP_BIN nltk==3.9.1
$TRAIN_PY -m nltk.downloader wordnet omw-1.4 || \
  echo "[WARN] nltk 数据下载失败：grpo_mt3_rule.py 会自动把 METEOR 权重重归一化到 charBLEU/charChrF（脚注声明）"
# （可选，后续 MT3 式 RL）trl 1.18.1
# $TRAIN_PY -m pip install $PIP_BIN trl==1.18.1

echo "=== [2/3] COMET 专用环境 ${ENV_COMET}（transformers 4.57.6，勿与训练 env 混用） ==="
if ! $CONDA env list | grep -q "^${ENV_COMET} "; then
  $CONDA create -y -n "$ENV_COMET" python="$PY_VER"
fi
COMET_PY=$($CONDA run -n "$ENV_COMET" which python)
$COMET_PY -m pip install --upgrade pip
$COMET_PY -m pip install $PIP_BIN \
    transformers==4.57.6 \
    unbabel-comet==2.2.7 \
    sacrebleu==2.6.0
# sacrebleu 仅用于旧口径对照；主指标一律用套件内自实现 charBLEU/charChrF（顺序不变）

echo "=== [3/3] 校验 ==="
$TRAIN_PY -c 'import torch, transformers, flash_attn, bitsandbytes, yaml; print("train env OK: torch", torch.__version__, "| tf", transformers.__version__)'
$TRAIN_PY -c 'import deepspeed; print("deepspeed", deepspeed.__version__)' || echo "[WARN] deepspeed 安装失败（ZeRO-3 全量训练前必须解决）"
$COMET_PY -c 'import transformers, comet; print("comet env OK: tf", transformers.__version__, "| comet", comet.__version__)'

echo "=== 完成。请核对 configs/paths.yaml 的 env.train_python / env.comet_python 指向 ==="
echo "    train: $TRAIN_PY"
echo "    comet: $COMET_PY"
echo "=== 另：51 根分区 /tmp 常年满，所有任务 export TMPDIR=/mnt/sdb/zwr/tmp（见 paths.yaml env.tmpdir） ==="
