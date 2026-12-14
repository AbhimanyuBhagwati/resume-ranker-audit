#!/bin/bash
# Serve the language model on port 8100 with vLLM. On a Mac this needs the vllm-metal plugin:
# https://github.com/vllm-project/vllm-metal
# Usage: ./serve.sh [model] [port]     Set VLLM=/path/to/vllm if it is not on your PATH.
MODEL=${1:-mlx-community/Qwen3-4B-Instruct-2507-4bit}; PORT=${2:-8100}
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
exec "${VLLM:-vllm}" serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name llm \
  --max-model-len "${MAX_LEN:-8192}" --max-num-seqs "${MAX_SEQS:-32}" --gpu-memory-utilization "${GPU_UTIL:-0.35}" ${EXTRA}
