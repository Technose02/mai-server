#!/bin/bash
# THE launcher: bound to 0.0.0.0, serving the whole catalogue.
#
# **A launcher no longer chooses a backend.** Since A1/A2 every profile names its own
# `backend.config.executable` (a Vulkan *or* a ROCm build of llama.cpp) and the gateway spawns
# exactly that binary, so this one script serves every profile: moving from a ROCm `mlock`
# profile to a Vulkan full-GPU one is a model switch, not a restart with other flags. That is why
# `run_rocm.sh` / `run_vulkan.sh` are gone.
#
# What *is* still deployment-wide is **environment**. The Vulkan device pin below is read by
# the Vulkan builds and ignored by the ROCm ones (that build has no Vulkan backend at all), so
# setting it for every start is safe — and no profile sets `env` itself. Do **not** set
# RADV_PERFTEST=nogttspill: with the default gtt_spill, RADV's VRAM-domain allocations (including
# the discardable GE-rings BO) can fall back to GTT; nogttspill leaves them VRAM-only and the
# 512 MiB VRAM carveout then answers `-ENOMEM` -> `device lost on Vulkan0` under long prefills.
export GGML_VK_VISIBLE_DEVICES=0
#
# TLS is **on** — this is the script for the outside world. The gateway reads
# `letsencrypt/<SERVER_DOMAIN>/{fullchain,privkey}.pem` relative to its **crate directory**
# (`CARGO_MANIFEST_DIR`, a compile-time constant), i.e. `gw-server/letsencrypt/w0zteduifhh6rjyc.myfritz.net/`
# in this checkout (gitignored, present on this box, valid to 2027-03-13). The router forwards
# `https://<domain>:8080` → this machine's **8443**, so the TLS handshake happens *here*: serving
# plain HTTP on 8443 makes every outside request fail at the handshake, which is exactly what a
# `--no-https` default did once.
#
# `PLAIN=1 ./run.sh` serves HTTP on 8443 instead — only for a local reverse proxy that terminates
# TLS itself, or for debugging. Over plain HTTP the **model list** (`/v1/models`,
# `/slot-n/api/v1/models`) is readable without the key — it is the discovery route the chat UI
# reads — while everything that *runs* a model (completions, embeddings, `/api/sd`) still requires
# the bearer token (measured: 401 without, 401 wrong, 200 right).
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

https_flag=""
if [ "${PLAIN:-0}" = "1" ]; then
  https_flag="--no-https"
  echo "PLAIN=1: serving HTTP on 8443 - only correct behind a TLS-terminating proxy" >&2
else
  # The certificates live under the *crate* directory (`CARGO_MANIFEST_DIR/letsencrypt/…`), which
  # is what the gateway loads — not the repo root, and only the active `SERVER_DOMAIN` (other
  # domain directories may be leftover expired certs and must not trigger this warning).
  server_domain=$(sed -n 's/^const SERVER_DOMAIN: &str = "\([^"]*\)";/\1/p' gw-server/src/main.rs | head -n1)
  if [ -z "$server_domain" ]; then
    echo "could not read SERVER_DOMAIN from gw-server/src/main.rs" >&2
    exit 1
  fi
  cert="gw-server/letsencrypt/$server_domain/fullchain.pem"
  key="gw-server/letsencrypt/$server_domain/privkey.pem"
  if [ ! -f "$cert" ] || [ ! -f "$key" ]; then
    echo "no certificate pair for '$server_domain' under $(pwd)/gw-server/letsencrypt/$server_domain/ - the gateway panics" >&2
    echo "without it. Install them (see gw-server/letsencrypt/$server_domain/update-certs.sh), or run" >&2
    echo "PLAIN=1 ./run.sh if something in front of this port terminates TLS." >&2
    exit 1
  fi
  # A TLS front door with an expired certificate is down for every client; say so once, up front.
  if ! openssl x509 -checkend 0 -noout -in "$cert" >/dev/null 2>&1; then
    echo "WARNING: expired certificate: $cert - clients will refuse the connection" >&2
  fi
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
  --nonstream-json-keepalive \
  --memfree-reserve-gib "${RESERVE_GIB:-6}" 2>&1 | tee -a "$LOGFILE"