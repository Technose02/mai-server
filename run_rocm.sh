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
# Reserve 6 GiB (not the 8 GiB default): the fully-resident 104 GiB agent
# (qwen3.8-flash-next-thinking-ud-q4-k-xl-cq8-262k, 16-18 t/s at ctx 262144) consumes ~111 GiB of
# MemAvailable, so on a 125 GiB box it needs 117 GiB and the default 8 GiB reserve pushed it to 119 --
# above what a normal desktop state provides. Measured with 6: starts, 18.12 t/s, leaves ~9 GiB
# available, 0 device errors. Lower it, not the declaration: the declaration is the measurement.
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
# `--kv-cache-profiles 4`: the flag counts TABLE ENTRIES and entry 0 is the chat profile, which has
# no URL (D43). 4 therefore enables default/slot-1/slot-2/slot-3 and routes the three that have
# segments — the flag's own default of 3 would leave `/slot-3/api/v1/...` a 404 (operator's pi agent,
# 2026-11-16). The comment has to live *here*: a `#` inside the continued command line would end the
# command and the remaining flags would be run as a separate command.
cargo run --release -p gw-server -- \
  --api-key $MAI_SERVER_APIKEY \
  --log-request-info \
  --kv-cache-profiles 4 \
  --memfree-reserve-gib 6 \
  --rocm 2>&1 | tee -a "$LOGFILE"