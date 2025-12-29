# Distributed Inference Deployment: Qwen3-235B on Multi-Node Ray Cluster

## Overview

This document describes the deployment of a large language model (Qwen3-235B-A22B-GPTQ-Int4) across a distributed Ray cluster spanning two DGX Spark nodes using vLLM.

**Model**: Qwen/Qwen3-235B-A22B-GPTQ-Int4  
**Software Stack**: vLLM with Ray distributed backend  
**Hardware Stack**: 2x DGX Spark nodes

## Background

The Qwen3-235B model in Int4 quantization format requires approximately 135-140 GB of VRAM for loading. A single DGX Spark node provides 120 GB of VRAM, which is insufficient. Initial deployment attempts resulted in immediate Out-of-Memory (OOM) errors. A distributed deployment across two nodes is therefore required to accommodate the model's memory footprint.

## Deployment Procedure

### 1. Physical Network Configuration

Establish a direct point-to-point connection between nodes using 200GbE interfaces.

- **Interface**: `enp1s0f0np0`
- **Connection**: Direct QSFP cable connection (back-to-back, no intermediate router)
- **Purpose**: High-bandwidth, low-latency inter-node communication

### 2. IP Address Configuration

Configure static IPv4 addresses on the 200GbE interface for both nodes to enable direct communication without routing.

#### Head Node (Spark A)

```bash
# Bring interface online
sudo ip link set enp1s0f0np0 up

# Clear existing IP configurations
sudo ip addr flush dev enp1s0f0np0

# Assign static IP address
sudo ip addr add 192.168.100.1/24 dev enp1s0f0np0

# Verify configuration
ip addr show enp1s0f0np0
```

#### Worker Node (Spark B)

```bash
# Bring interface online
sudo ip link set enp1s0f0np0 up

# Clear existing IP configurations
sudo ip addr flush dev enp1s0f0np0

# Assign static IP address
sudo ip addr add 192.168.100.2/24 dev enp1s0f0np0

# Verify connectivity to head node
ping -c 3 192.168.100.1
```

### 3. Model Distribution

Transfer the model files (130+ GB) from the head node to the worker node over the 200GbE link.

#### Worker Node (Spark B) - Receiver

```bash
# Create target directory
mkdir -p /raid/llm-data/models/Qwen

# Start netcat listener on port 9999 and extract received archive
cd /raid/llm-data/models/Qwen
nc -l -p 9999 | tar -xvf -
```

#### Head Node (Spark A) - Sender

```bash
cd /raid/llm-data/models/Qwen

# Archive and transmit model directory over network
tar -cvf - Qwen3-235B-A22B-Instruct-GPTQ-Int4 | nc 192.168.100.2 9999
```

### 4. Swap Space Configuration

Configure swap space on both nodes to prevent process termination during model loading, which may temporarily exceed available RAM.

**Execute on both nodes:**

```bash
# Allocate 32GB swap file
sudo fallocate -l 32G /swapfile

# Restrict permissions
sudo chmod 600 /swapfile

# Initialize swap filesystem
sudo mkswap /swapfile

# Enable swap
sudo swapon /swapfile
```

### 5. Docker Compose Configuration

Create `docker-compose.yml` on both nodes with the following configuration:

```yaml
version: '3.8'

services:
  vllm:
    image: vllm/vllm-openai:nightly-aarch64
    container_name: vllm-node
    network_mode: "host"
    ipc: "host"
    shm_size: '60gb'
    privileged: true
    restart: always
    
    # Override default entrypoint for manual control
    entrypoint: /bin/bash

    # GPU device access configuration
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

    volumes:
      - /raid/llm-data/models:/models
      - /usr/local/cuda/bin:/usr/local/cuda/host-bin:ro
    
    environment:
      # Network configuration
      - VLLM_HOST_IP=${NODE_IP}
      - NCCL_SOCKET_IFNAME=enp1s0f0np0
      - GLOO_SOCKET_IFNAME=enp1s0f0np0
      - NCCL_IB_DISABLE=1
      - NCCL_P2P_DISABLE=1
      - NCCL_DEBUG=INFO
      - GLOO_SOCKET_FAMILY=INET
      - NCCL_SOCKET_FAMILY=AF_INET
      - RAY_GRPC_ENABLE_IPV6=0
      
      # Stability and hardware compatibility
      - TRITON_PTXAS_PATH=/usr/local/cuda/host-bin/ptxas
      - VLLM_USE_V1=0
      - VLLM_ENABLE_V1_ENGINE=0
      - RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
      - RAY_memory_monitor_refresh_ms=0
      - VLLM_RPC_TIMEOUT=1200
      
    command: -c "sleep infinity"
```

### 6. Ray Cluster Initialization and vLLM Startup

#### Worker Node

```bash
export NODE_IP=192.168.100.2
docker-compose run -d --name vllm-worker vllm \
  -c "ray start --address=192.168.100.1:6379 --node-ip-address=192.168.100.2 --num-gpus=1 --block"
```

#### Head Node

```bash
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
```

## Configuration Rationale

### Docker Compose Environment Variables

#### `VLLM_USE_V1=0` / `VLLM_ENABLE_V1_ENGINE=0`
**Issue**: Engine crashes due to experimental V1 engine incompatibility with distributed architecture on Blackwell GB10 GPUs, resulting in EngineCore failures.  
**Solution**: Force legacy V0 engine execution path.

#### `NCCL_IB_DISABLE=1`
**Issue**: System attempts to use InfiniBand (RDMA) protocols over Ethernet interface, causing immediate communication failures.  
**Solution**: Disable InfiniBand transport, forcing TCP/IP communication.

#### `GLOO_SOCKET_FAMILY=INET`
**Issue**: PyTorch TCPStore attempts IPv6 connection using unconfigured addresses (e.g., `fdff:ffff...`) on private link.  
**Solution**: Explicitly configure IPv4-only socket family.

#### `RAY_memory_monitor_refresh_ms=0`
**Issue**: Ray's memory monitor terminates workers when RAM utilization exceeds 95%. Model loading requires 100% RAM utilization with overflow into swap space.  
**Solution**: Disable memory monitoring to allow full RAM utilization.

#### `deploy.resources.reservations.devices: [gpu]`
**Issue**: Docker Compose does not automatically apply `--gpus all` flag, resulting in `libcuda.so` errors and GPU inaccessibility.  
**Solution**: Explicitly configure GPU device reservation in Docker Compose YAML.

#### `TRITON_PTXAS_PATH=/usr/local/cuda/host-bin/ptxas`
**Issue**: Containerized CUDA toolkits may be stripped or version-mismatched with host Blackwell drivers, causing Triton compilation failures with "File not found" errors.  
**Solution**: Mount host CUDA binaries and explicitly set PTX assembler path.

#### `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1`
**Issue**: Ray's default behavior masks GPU visibility from vLLM, causing vLLM to fail GPU detection. vLLM requires direct GPU access for proper initialization.  
**Solution**: Prevent Ray from modifying `CUDA_VISIBLE_DEVICES`, allowing vLLM direct GPU access.

#### `VLLM_RPC_TIMEOUT=1200`
**Issue**: Default 60-second RPC timeout causes head node to assume worker failure during disk-intensive model loading, resulting in cluster-wide TimeoutError.  
**Solution**: Extend timeout to 1200 seconds (20 minutes) to accommodate model loading operations.

### vLLM Startup Parameters

#### `--tensor-parallel-size 2`
Distributes model computation across 2 GPUs, creating a unified virtual GPU for inference.

#### `--trust-remote-code`
Required for Qwen models that utilize custom Python implementations for tokenization and modeling layers.

#### `--quantization gptq`
Specifies GPTQ quantization format for the Int4 (4-bit) model variant, ensuring correct kernel selection for efficient weight decompression.

#### `--distributed-executor-backend ray`
Forces vLLM to use Ray's distributed executor instead of custom kernels optimized for InfiniBand, which are incompatible with Ethernet-based Blackwell deployments.

#### `--disable-custom-all-reduce`
Disables vLLM's custom all-reduce implementation, falling back to standard NCCL communication paths for improved stability.

#### `--enforce-eager`
Disables CUDA graph capture (eager execution mode) due to known driver bugs in Blackwell GB200/GB10 chips that cause segmentation faults or core dumps during graph capture in distributed configurations.

## Performance Benchmarks

```
========================================
BENCHMARK RESULTS
========================================
Total Tokens Generated : 512
Time to First Token    : 0.2439 s  (Latency)
Generation Speed       : 13.80 tok/s (Throughput)
Total Duration         : 37.28 s
========================================
```

### GPU Utilization

The following graph shows GPU utilization during the benchmark test:

![GPU Utilization During Benchmark](GPU-Util.png)
