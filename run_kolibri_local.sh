#!/bin/bash
# One log file per run (KV-LOSS-FINDINGS R1): the trace of a run must survive the next start.
mkdir -p logs
LOGFILE="logs/gateway-$(date -u +%Y%m%dT%H%M%SZ).log"
ls -1t logs/gateway-*.log 2>/dev/null | tail -n +6 | xargs -r rm --
# KV-LOSS-FINDINGS E1: make every KV prefix mismatch visible at WARN in this log
export LLAMA_SERVER_SLOTS_DEBUG=1
export LLAMA_SERVER_SLOTS_N_DIFF=40
source .kolibri.env
cargo run --release -p gw-server -- \
  --port 11434 \
  --override-host-ip 127.0.0.1 \
  --no-https \
  --api-key $MAI_SERVER_NO_APIKEY \
  --log-request-info \
  --vulkan 2>&1 | tee -a "$LOGFILE"
