#!/bin/bash
# The same gateway, on the ROCm backend. Two launchers, one backend each — that is deliberate
# (D63/D64): Vulkan owns the full-GPU profile (22 t/s, needs an empty box) and the `mmap` agents;
# ROCm owns the desktop profiles — `mlock` (27B measured 19.73 t/s) and `cpu-moe`
# (104 GiB at ctx 262144 measured 14.7-15.3 t/s, 33-48 GiB resident).
#
# What ROCm cannot do is `load-mode: mmap` with the experts on the GPU: it spins at context init and
# /health never answers (KB §7.1). The gateway refuses that shape by itself since D64, so an agent
# that was left on `mmap` (the IQ4_XS family, gpt-oss) fails fast with a message instead of hanging
# — run those from run_vulkan.sh.
#
# One log file per run (KV-LOSS-FINDINGS R1).
mkdir -p logs
LOGFILE="logs/gateway-rocm-$(date -u +%Y%m%dT%H%M%SZ).log"
ls -1t logs/gateway-rocm-*.log 2>/dev/null | tail -n +6 | xargs -r rm --
# KV-LOSS-FINDINGS E1: make every KV prefix mismatch visible at WARN in this log
export LLAMA_SERVER_SLOTS_DEBUG=1
export LLAMA_SERVER_SLOTS_N_DIFF=40
source .env
RUST_LOG=reqwest=info \
MAISERVER_LOG=info \
cargo run --release -p gw-server -- \
  --api-key $MAI_SERVER_APIKEY \
  --log-request-info \
  --rocm 2>&1 | tee -a "$LOGFILE"