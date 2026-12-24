#!/bin/bash
# The loopback launcher: 127.0.0.1, no TLS, port 11434 — for trying things on this box.
#
# Same rule as `run.sh`: **no backend is chosen here.** Each profile names its own
# `backend.config.executable`, so every profile (Vulkan or ROCm build) is servable from this
# script; the Vulkan environment below is ignored by the ROCm builds. Keep RADV_PERFTEST
# unset: `nogttspill` makes VRAM-domain BOs VRAM-only, which turns a full 512 MiB carveout into
# `-ENOMEM` at submit/`device lost on Vulkan0`.
export GGML_VK_VISIBLE_DEVICES=0
#
# Why loopback + no TLS: `--override-host-ip 127.0.0.1` makes the gateway treat the client as
# local, so it does not demand the deployment api key (it still accepts the one `.env` names, which
# is what keeps `curl -H "Authorization: Bearer $MAI_SERVER_NO_APIKEY"` working). Nothing outside
# this machine can reach it. Use `./run.sh` for the 0.0.0.0 instance.
#
# Port 11434 is the established local port (it stays clear of the 8443 the real launcher uses, so
# both can run side by side — the *backend* ports 11440/11441 are what a second instance must move,
# see AGENTS §1 rule A).

cd "$(dirname "$0")" || exit 1

# One log file per run (KV-LOSS-FINDINGS R1), same retention as `run.sh`.
mkdir -p logs
LOGFILE="logs/gateway-local-$(date -u +%Y%m%dT%H%M%SZ).log"
ls -1t logs/gateway-local-*.log 2>/dev/null | tail -n +6 | xargs -r rm --

export LLAMA_SERVER_SLOTS_DEBUG=1
export LLAMA_SERVER_SLOTS_N_DIFF=40

set -a
. ./.env
set +a

# An empty `--api-key` would mean "clients must send `Bearer `" — leave the flag out instead, so a
# loopback instance without a key in `.env` simply needs no key.
if [ -n "${MAI_SERVER_NO_APIKEY:-}" ]; then
  key_args=(--api-key "$MAI_SERVER_NO_APIKEY")
else
  key_args=()
fi

RUST_LOG=reqwest=info MAISERVER_LOG=info \
cargo run --release -p gw-server -- \
  --port 11434 \
  --override-host-ip 127.0.0.1 \
  --no-https \
  "${key_args[@]}" \
  --log-request-info \
  --nonstream-json-keepalive \
  --memfree-reserve-gib "${RESERVE_GIB:-6}" 2>&1 | tee -a "$LOGFILE"