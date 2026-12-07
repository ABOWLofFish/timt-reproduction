#!/usr/bin/env bash
# smoke_driver.sh — 每基座微步 SFT 冒烟 + 结构率验收（spec §3.4），51 机上等空卡自动排队。
# 队列: smoke_qwen35_cpr → smoke_qwen35_direct → smoke_qwen3vl_cpr（断点可重入，state 文件）
# 验收判据（spec §3.4，n=20）:
#   CPR 变体: <think>…</think><answer>…</answer> 结构率 ≥95%（think_rate≥0.95）且 <answer> 提取 ≥98%
#   Direct 变体: <think> 泄漏率 ≤5%（think_rate≤0.05）
# 铁律: 空卡判定 = 显存 <1000MiB 且无 compute 进程；只跑自己的任务，绝不 kill 他人进程。
# 用法: bash train/smoke_driver.sh            # 缺省读 <kit>/configs/paths.yaml
set -u

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KIT=$(cd "$SCRIPT_DIR/.." && pwd)
CONFIG="$KIT/configs/paths.yaml"
[ -f "$CONFIG" ] || CONFIG="$KIT/configs/paths.yaml.example"   # 未改名时回退模板

# --- 用训练环境里的 python 解析 paths.yaml（自带 pyyaml） ---
YAML_PY="${YAML_PY:-/home/zwr/data/anaconda3/envs/qwen3vl_eval/bin/python}"
cfg() { # cfg "<python 表达式>"
  "$YAML_PY" - "$CONFIG" "$1" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
print(eval(sys.argv[2]))
PY
}

ENV=$(cfg "c['env']['train_python']")
TMPDIR_SET=$(cfg "c['env']['tmpdir']")
WORKDIR=$(cfg "c['workdir']")
MODEL_ROOT=$(cfg "c['models']['qwen35_4b'].rsplit('/',1)[0]")
MMTIT_ANN=$(cfg "c['data']['mmtit_annotation']")
MMTIT_IMG=$(cfg "c['data']['mmtit_images']")
mkdir -p "$TMPDIR_SET"
export TMPDIR="$TMPDIR_SET"    # 51 根分区 /tmp 100% 满的教训

cd "$WORKDIR" || { echo "[FATAL] cannot cd $WORKDIR"; exit 1; }
LOG=logs/smoke_driver.log
STATE=logs/smoke_driver.state
mkdir -p logs models/timt_smoke preds/smoke

log() { echo "[$(date +%F_%T)] $*" >> "$LOG"; }

find_free_gpu() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | while IFS=, read -r idx mu; do
    [ -z "$idx" ] && continue
    mu_n=$(echo "$mu" | tr -dc '0-9')
    apps=$(nvidia-smi -i "$idx" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
    if [ -n "$mu_n" ] && [ "$mu_n" -lt 1000 ] && [ "$apps" = "0" ]; then echo "$idx"; break; fi
  done
}

check_structure() { # $1=name $2=variant $3=logfile；输出 ACCEPT 或 FAIL 原因
  local line think ans empty
  line=$(grep '^\[done\]' "$3" | tail -1)
  think=$(echo "$line" | sed -n 's/.*think_rate=\([0-9.]*\).*/\1/p')
  ans=$(echo "$line" | sed -n 's/.*answer_rate=\([0-9.]*\).*/\1/p')
  empty=$(echo "$line" | sed -n 's/.*empty_rate=\([0-9.]*\).*/\1/p')
  if [ -z "$think" ] || [ -z "$ans" ]; then
    echo "FAIL no [done] line in $3"; return 1
  fi
  if [ "$2" = "direct" ]; then
    if awk -v t="$think" 'BEGIN{exit !(t<=0.05)}'; then
      echo "ACCEPT think_leak=$think<=0.05"
    else
      echo "FAIL direct think_leak=$think>0.05"; return 1
    fi
  else
    if awk -v t="$think" -v a="$ans" 'BEGIN{exit !(t>=0.95 && a>=0.98)}'; then
      echo "ACCEPT think=$think>=0.95 answer=$ans>=0.98 empty=$empty"
    else
      echo "FAIL think=$think(<0.95) or answer=$ans(<0.98)"; return 1
    fi
  fi
}

run_smoke() { # $1=name $2=variant $3=base_dir_name
  if grep -q "done_$1" "$STATE" 2>/dev/null; then log "skip $1 (done)"; return 0; fi
  if grep -q "fail_$1" "$STATE" 2>/dev/null; then log "skip $1 (previously failed)"; return 0; fi
  local gpu verdict
  while true; do
    gpu=$(find_free_gpu)
    [ -n "$gpu" ] && break
    log "no free GPU, sleep 300s"
    sleep 300
  done
  log "launch $1 variant=$2 base=$3 on GPU$gpu"
  CUDA_VISIBLE_DEVICES=$gpu "$ENV" "$KIT/train/train_timt_sft.py" \
    --base "$MODEL_ROOT/$3" \
    --train "$WORKDIR/data/sft_trial_${3}_${2}.jsonl" --variant "$2" \
    --out "$WORKDIR/models/timt_smoke/$1" --max-steps 50 --batch 2 --accum 2 --size-longest 589824 \
    --lr 3e-5 --optim paged_adamw_8bit \
    > "logs/smoke_$1.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! grep -q "SFT DONE" "logs/smoke_$1.log"; then
    log "FAIL $1 (train rc=$rc)"
    echo "fail_$1" >> "$STATE"
    return 1
  fi
  log "train $1 OK -> structure check"
  if [ ! -d "$WORKDIR/models/timt_smoke/$1" ]; then
    log "FAIL $1 (no model dir)"
    echo "fail_$1" >> "$STATE"
    return 1
  fi
  CUDA_VISIBLE_DEVICES=$gpu "$ENV" "$KIT/train/infer_timt.py" \
    --model "$WORKDIR/models/timt_smoke/$1" --variant "$2" \
    --mode mmtit --annotation "$MMTIT_ANN" --imgdir "$MMTIT_IMG" \
    --direction other2zh --out "$WORKDIR/preds/smoke/${1}_mmtit_o2z.jsonl" --n 20 \
    >> "logs/smoke_$1.log" 2>&1
  verdict=$(check_structure "$1" "$2" "logs/smoke_$1.log" 2>&1) || true
  log "$1 verdict=$verdict"
  case "$verdict" in
    ACCEPT*) echo "done_$1" >> "$STATE"; log "smoke $1 ACCEPT" ;;
    *) echo "fail_$1" >> "$STATE"; log "smoke $1 REJECT: $verdict" ;;
  esac
  sleep 5
}

log "driver start (kit=$KIT)"
run_smoke smoke_qwen35_cpr cpr Qwen3.5-4B
run_smoke smoke_qwen35_direct direct Qwen3.5-4B
run_smoke smoke_qwen3vl_cpr cpr Qwen3-VL-4B-Instruct
log "driver ALL DONE"
