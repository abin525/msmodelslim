export VLLM_VERSION=0.11.0
export HCCL_IF_IP=192.168.9.123
export GLO0_SOCKET_IFNAME="enp189s0f0"

export TP_SOCKET_IFNAME="enp189s0f0"
export HCCL_SOCKET_IFNAME="enp189s0f0"
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSIZE_MODE="AIV"
export PYTHON_NPU_ALLOC_CONF=enpandable_segments:true
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=100
export VLLM_USE_V1=1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=0



vllm serve /home/yelinzhong/save/Qwen3-Coder-480B-A35B-Instruct \
--served-model-name qwen \
--host 0.0.0.0 \
--port 20004 \
--no-enable-prefix-caching \
--async-scheduling \
--tensor-parallel-size 8 \
--data-parallel-size 1 \
--data-parallel-size-local 1 \
--data-parallel-start-rank 0 \
--data-parallel-address 192.168.9.123 \
--data-parallel-rpc-port 2347 \
--max-num-seqs 128 \
--max-model-len 32768 \
--max-num-batched-tokens 8192 \
--gpu-memory-utilization 0.9 \
--enable-expert-parallel \
--quantization ascend
--trust-remote-code 
--additional-config '{"ascend_scheduler_config":{"enabled":false}}'