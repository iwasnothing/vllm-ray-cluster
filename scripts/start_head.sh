docker rm -f vllm-head
export NODE_IP=192.168.100.1

docker-compose run -d --name vllm-head vllm \
  -c "ray start --head --port=6379 --node-ip-address=192.168.100.1 --num-gpus=1 --block & \
  sleep 10 && \
  python3 -m vllm.entrypoints.openai.api_server \
  --model /models/Qwen/Qwen3-235B-A22B-Instruct-GPTQ-Int4 \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --trust-remote-code \
  --quantization gptq \
  --distributed-executor-backend ray \
  --disable-custom-all-reduce \
  --enforce-eager"
