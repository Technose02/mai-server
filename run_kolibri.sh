#!/bin/bash
# One log file per run (KV-LOSS-FINDINGS R1): the trace of a run must survive the next start.
mkdir -p logs
LOGFILE="logs/gateway-$(date -u +%Y%m%dT%H%M%SZ).log"
ls -1t logs/gateway-*.log 2>/dev/null | tail -n +6 | xargs -r rm --
# KV-LOSS-FINDINGS E1: make every KV prefix mismatch visible at WARN in this log
export LLAMA_SERVER_SLOTS_DEBUG=1
export LLAMA_SERVER_SLOTS_N_DIFF=40
source .kolibri.env
# A measurement harness, not a launcher: `run.sh` / `run_local.sh` are the two real ones. It starts a
# gateway with a deployment that `.kolibri.env` describes, so the *model under test* comes from there
# — `DEFAULT_LLM` is the variable since D79 (`DEFAULT_CHAT_LLM` is dead, and an old `.kolibri.env`
# that still sets it silently serves the deployment default instead of kolibri).
# No `--vulkan`: the profile names its binary (A2b), and the flag only logs a warning now.
RUST_LOG=reqwest=info \
MAISERVER_LOG=info \
cargo run --release -p gw-server -- \
  --api-key $MAI_SERVER_APIKEY \
  --log-request-info 2>&1 | tee -a "$LOGFILE"
