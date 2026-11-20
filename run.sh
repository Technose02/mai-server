#!/bin/bash
# THE launcher: bound to 0.0.0.0, serving the whole catalogue.
#
# **A launcher no longer chooses a backend.** Since A1/A2 every profile names its own
# `backend.config.executable` (a Vulkan *or* a ROCm build of llama.cpp) and the gateway spawns
# exactly that binary, so this one script serves every profile: moving from a ROCm `mlock`
# profile to a Vulkan full-GPU one is a model switch, not a restart with other flags. That is why
# `run_rocm.sh` / `run_vulkan.sh` are gone.
#
# What *is* still deployment-wide is **environment**. The Vulkan device pin and the RADV knob
# below are read by the Vulkan builds and ignored by the ROCm ones (that build has no Vulkan
# backend at all), so setting them for every start is safe — and no profile sets `env` itself.
export GGML_VK_VISIBLE_DEVICES=0
export RADV_PERFTEST=nogttspill
#
# TLS: the gateway enables HTTPS by default and reads
# `letsencrypt/<SERVER_DOMAIN>/{fullchain,privkey}.pem` at startup (a compile-time path in
# `gw-server/src/main.rs`). `letsencrypt/` is gitignored and **not present in this checkout**, and
# a missing file is an `.unwrap()` panic — so the default here is **plain HTTP on 8443**, with the
# api key as the only gate. Certificates in place → `TLS=1 ./run.sh` (HTTPS on the same port).
#
# What plain HTTP on 0.0.0.0 exposes: the **model list** (`/v1/models`, `/slot-n/api/v1/models`)
# is deliberately unauthenticated — it is the discovery endpoint the chat UI reads — so the
# catalogue (589 ids) is world-readable on the port. Everything that *runs* a model
# (completions, embeddings, /api/sd) requires the bearer key. Measured 2026-11-20:
# `/v1/models` → 200 without a key, `/api/v1/chat/completions` → **401** without one,
# 401 with a wrong one, 200 with the right one.
#
# Reserve: 6 GiB, not the 8 GiB default. The fully-resident 104 GiB profile
# (`qwen3.8-flash-next-ud-q4-k-xl-262k-cq8`) consumes ~111 GiB of `MemAvailable`, so on a 125 GiB
# box it needs 117 and the 8 GiB reserve refuses it on a normal desktop state. Raise it with
# `RESERVE_GIB=8 ./run.sh` on a busy desktop, lower it never.
#
# Everything host-shaped is a flag, so this script stays short: `./run.sh --help`-equivalent is
# `README.md` § Running / § Flags.

cd "$(dirname "$0")" || exit 1

# One log file per run (KV-LOSS-FINDINGS R1): the trace of a run must survive the next start.
mkdir -p logs
LOGFILE="logs/gateway-$(date -u +%Y%m%dT%H%M%SZ).log"
ls -1t logs/gateway-*.log 2>/dev/null | tail -n +6 | xargs -r rm --

# KV-LOSS-FINDINGS E1: make every KV prefix mismatch visible at WARN in this log.
export LLAMA_SERVER_SLOTS_DEBUG=1
export LLAMA_SERVER_SLOTS_N_DIFF=40

# `.env` carries the deployment (api key, DEFAULT_LLM, SD_CLI_EXECUTABLE, …). `set -a` so a line
# that is not `export`ed still reaches the gateway.
set -a
. ./.env
set +a

if [ -z "${MAI_SERVER_APIKEY:-}" ]; then
  echo "MAI_SERVER_APIKEY is empty or unset - refusing to bind 0.0.0.0 without a key." >&2
  echo "set it in ./.env, or use ./run_local.sh for a loopback instance." >&2
  exit 1
fi

https_flag="--no-https"
if [ "${TLS:-0}" = "1" ]; then
  # No domain hardcoded here: the gateway's `SERVER_DOMAIN` is a compile-time constant, and the
  # only thing this script needs to know is that *some* certificate pair exists to load.
  if ! ls letsencrypt/*/fullchain.pem >/dev/null 2>&1; then
    echo "TLS=1 but there is no 'letsencrypt/<domain>/fullchain.pem' under $(pwd)." >&2
    echo "install the certificates, or run without TLS (the default: plain HTTP on 8443)." >&2
    exit 1
  fi
  https_flag=""
fi

# The log level and the slot-diff warning are environment for the *gateway*, so they sit on the
# command line itself: a `#` comment inside a `\`-continued line ends the command (AGENTS trap 3),
# which is exactly how these two were silently not applied once.
RUST_LOG=reqwest=info MAISERVER_LOG=info \
cargo run --release -p gw-server -- \
  --port 8443 \
  $https_flag \
  --api-key "$MAI_SERVER_APIKEY" \
  --log-request-info \
  --memfree-reserve-gib "${RESERVE_GIB:-6}" 2>&1 | tee -a "$LOGFILE"