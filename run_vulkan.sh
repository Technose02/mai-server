#!/bin/bash
# One log file per run (KV-LOSS-FINDINGS R1): the trace of a run must survive the next start.
mkdir -p logs
LOGFILE="logs/gateway-$(date -u +%Y%m%dT%H%M%SZ).log"
ls -1t logs/gateway-*.log 2>/dev/null | tail -n +6 | xargs -r rm --
# KV-LOSS-FINDINGS E1: make every KV prefix mismatch visible at WARN in this log
export LLAMA_SERVER_SLOTS_DEBUG=1
export LLAMA_SERVER_SLOTS_N_DIFF=40
source .env
# The Vulkan device pin + RADV knob used to be injected by gw-server; the gateway no longer
# knows the word "vulkan" (design §7), so the deployment sets them here.
export GGML_VK_VISIBLE_DEVICES=0
export RADV_PERFTEST=nogttspill
# The log level and the slot-diff warning are *environment for the gateway*, so they sit on the
# command line itself: a `#` comment inside a `\`-continued line ends the command (AGENTS trap 13),
# which is exactly how these two were silently not applied.
RUST_LOG=reqwest=info MAISERVER_LOG=info \
cargo run --release -p gw-server -- \
  --api-key $MAI_SERVER_APIKEY \
  --log-request-info  2>&1 | tee -a "$LOGFILE"
