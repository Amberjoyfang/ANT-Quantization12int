#!/usr/bin/env bash

# clm_run.sh

set -euo pipefail

source /tools/module_env.sh
module purge
module load cuda-cudnn/11.8-8.8.1

export CUDA_HOME=/tools/cluster-software/cuda-cudnn/cuda-11.8.0-8.8.1
# ★ 关键：为你的 GPU 架构编译扩展（A100=8.0；多机型可改成 "7.0;7.5;8.0;8.6;8.9;9.0"）
export TORCH_CUDA_ARCH_LIST="8.0"

TORCH_LIB=$(python - <<'PY'
import os, torch
print(os.path.join(os.path.dirname(torch.__file__), "lib"))
PY
)
export LD_LIBRARY_PATH="$TORCH_LIB:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

# ── 1. 参数 ────────────────────────────────────────────────
transformer_model=${1:-"/lustre/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B-2025Q1"}
dataset=${2:-"wikitext"}                                    # ← 修正变量名
dataset_config=${3:-"wikitext2_llama_block1024"}
dataset_path=${4:-"/workspace/I/fangqiyan/Quantization_design/wikitext2_llama_block1024"}
q_mode=${5:-"sa+ant-int-flint"}                             # ← 双模：权重=SA，激活=ANT在INT/FLINT自适应
q_bit=${6:-"6"}
batch_size=${7:-"1"}
port=${8:-"46669"}
desc=${9:-""}
n8=${10:-"0"}

# ── 2. 路径 ────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"         # .../llm/scripts
LLM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"           # .../llm
ANTQUANT_DIR="$(cd "${LLM_DIR}/../antquant" && pwd)"
QUANT_CUDA_DIR="$(cd "${LLM_DIR}/../quant" && pwd)"
ROOT_DIR="$(cd "${LLM_DIR}/.." && pwd)"

RUN_CLM_SCRIPT="${LLM_DIR}/run_clm.py"

# ── 3. PYTHONPATH ─────────────────────────────────────────
export PYTHONPATH="${ANTQUANT_DIR}:${QUANT_CUDA_DIR}:${LLM_DIR}:${PYTHONPATH:-}"

# ── 4. 日志 ───────────────────────────────────────────────
LOG_DIR="${LLM_DIR}/log"
mkdir -p "${LOG_DIR}/bigscience" "${LOG_DIR}/facebook"

if [ "$dataset" = "wikitext" ] ; then
  log_name="${transformer_model##*/}_${dataset_config}_${q_bit}bit_bs${batch_size}_${desc}"
else
  log_name="${transformer_model##*/}_${dataset}_${q_bit}bit_bs${batch_size}_${desc}"
fi

# 可选：关闭 wandb 提示
report_to="none"

# ── 5. 执行 ───────────────────────────────────────────────
cd "${SCRIPT_DIR}"

torchrun \
  --nproc_per_node=1 \
  --master_port="${port}" \
  "${RUN_CLM_SCRIPT}" \
  --model_name_or_path "${transformer_model}" \
  --dataset_name "${dataset}" \
  --dataset_config_name "${dataset_config}" \
  --dataset_path "${dataset_path}" \
  --output_dir "checkpoints/${transformer_model##*/}" \
  --do_eval \
  --mode "${q_mode}" \
  --wbit "${q_bit}" \
  --abit "${q_bit}" \
  --a_low 75 --a_up 250 \
  --w_low 75 --w_up 250 \
  --layer_8bit_n "${n8}" \
  --eval_batch_size "${batch_size}" \
  --train_batch_size "${batch_size}" \
  --quantize_batch_size "${batch_size}" \
  --block_size 512 \
  --report_to "${report_to}" \
  2>&1 | tee "${LOG_DIR}/${log_name}.log"
