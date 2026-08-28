#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/home/gbk/.cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6}"
TRACE_PATH="${ROUTEINFRA_VLLM_FRONTDOOR_TRACE_PATH:-/tmp/vllm_frontdoor_trace.jsonl}"

cd "$ROOT_DIR"

export ROUTEINFRA_VLLM_FRONTDOOR_TRACE="${ROUTEINFRA_VLLM_FRONTDOOR_TRACE:-1}"
export ROUTEINFRA_VLLM_FRONTDOOR_TRACE_PATH="$TRACE_PATH"
export PYTHONPATH="/tmp/FlexKV:$ROOT_DIR"
export VLLM_USE_V1=1
export FLEXKV_SERVER_CLIENT_MODE=1
export FLEXKV_SERVER_RECV_PORT="${FLEXKV_SERVER_RECV_PORT:-ipc:///tmp/flexkv_server_real_evidence}"
export FLEXKV_LOG_LEVEL="${FLEXKV_LOG_LEVEL:-INFO}"
export FLEXKV_CPU_CACHE_GB="${FLEXKV_CPU_CACHE_GB:-1}"
export FLEXKV_ENABLE_METRICS="${FLEXKV_ENABLE_METRICS:-0}"
export FLEXKV_ENABLE_MPS="${FLEXKV_ENABLE_MPS:-0}"
export FLEXKV_PROFILE_GET="${FLEXKV_PROFILE_GET:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy=127.0.0.1,localhost,::1

exec /home/gbk/code/面向大模型推理的分层KVcache策略优化器/.venv-flexkv/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port 18081 \
  --served-model-name tinyllama-1.1b-chat \
  --kv-transfer-config '{"kv_connector":"FlexKVConnectorV1","kv_role":"kv_both","kv_rank":0,"kv_parallel_size":1,"kv_ip":"127.0.0.1","kv_port":14590,"engine_id":"flexkv-real-evidence-local","kv_connector_extra_config":{}}' \
  --uvicorn-log-level debug \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.25 \
  --max-model-len 512 \
  --max-num-seqs 1 \
  --dtype float16 \
  --enable-prefix-caching \
  --enforce-eager
