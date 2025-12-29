#!/bin/sh
#
docker run -d \
  --name vllm-qwen-235b \
  --gpus all \
  --ipc=host \
  --net=host \
  -v /raid/llm-data/models:/models \
  -v /usr/local/cuda/bin:/usr/local/cuda/host-bin:ro \
  -e TRITON_PTXAS_PATH=/usr/local/cuda/host-bin/ptxas \
  -e VLLM_USE_V1=0 \
  vllm/vllm-openai:nightly-aarch64 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model /models/Qwen/Qwen3-235B-A22B-Instruct-GPTQ-Int4 \
  --quantization gptq \
  --max-num-seqs 16 \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --port 8000 \
  --trust-remote-code \
  --gpu-memory-utilization 0.98 \
  --enforce-eager
