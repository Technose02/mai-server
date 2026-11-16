#!/bin/bash
# One log file per run (KV-LOSS-FINDINGS R1): the trace of a run must survive the next start.
mkdir -p logs
LOGFILE="logs/gateway-$(date -u +%Y%m%dT%H%M%SZ).log"
ls -1t logs/gateway-*.log 2>/dev/null | tail -n +6 | xargs -r rm --
# KV-LOSS-FINDINGS E1: make every KV prefix mismatch visible at WARN in this log
export LLAMA_SERVER_SLOTS_DEBUG=1
export LLAMA_SERVER_SLOTS_N_DIFF=40
source .kolibri.env
# `--kv-cache-profiles 4`: the flag counts TABLE ENTRIES and entry 0 is the chat profile, which has
# no URL (D43). 4 therefore enables default/slot-1/slot-2/slot-3 and routes the three that have
# segments — the flag's own default of 3 would leave `/slot-3/api/v1/...` a 404 (operator's pi agent,
# 2026-11-16). The comment has to live *here*: a `#` inside the continued command line would end the
# command and the remaining flags would be run as a separate command.
cargo run --release -p gw-server -- \
  --port 11434 \
  --override-host-ip 127.0.0.1 \
  --no-https \
  --api-key $MAI_SERVER_NO_APIKEY \
  --log-request-info \
  --kv-cache-profiles 4 \
  --vulkan 2>&1 | tee -a "$LOGFILE"
