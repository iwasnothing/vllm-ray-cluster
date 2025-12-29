docker rm -f vllm-worker
export NODE_IP=192.168.100.2

# The --entrypoint here is redundant but safe; the YAML now handles it too.
docker-compose run -d --name vllm-worker vllm \
  -c "ray start --address=192.168.100.1:6379 --node-ip-address=192.168.100.2 --num-gpus=1 --block"
