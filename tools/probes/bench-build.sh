#!/bin/bash
# Bounded llama-bench run (AGENTS §1 D): one build, one load mode, one variable at a time.
#
#   tools/probes/bench-build.sh /data0/inference/llama.cpp/build-vulkan-af5c58347f/bin/llama-bench \
#       /model_data/…/Inkling-2-Mini-UD-Q8_K_XL.gguf mlock vulkan-mlock
#   … /data0/inference/llama.cpp/build-rocm-af5c58347f/bin/llama-bench … mlock rocm-mlock
#
# Method, and why each knob is pinned:
#   * match the profile's flags (`-fa on`, `-b 2048 -ub 512`, `-ctk/-ctv` = the declared cache types,
#     `-ngl 99`, `-lm` = the declared load mode). A benchmark whose flags differ from the profile is
#     a number for a configuration nobody runs.
#   * `-d <depth>` puts the KV cache at a real depth: decode at d24576 is what a long conversation
#     sees; `-d 0` flatters the model.
#   * `-r 1 --no-warmup` and one variable per run, so a build-vs-build or backend-vs-backend table
#     has exactly one difference per row.
#   * llama-bench is quiet — it prints only the device lines. Those lines are worth keeping: they
#     say what the driver offers (`fp16: dot2 | bf16: 0 | fp4: 0` on RADV STRIX_HALO means no FP4 and
#     no bf16 cooperative matmul, so NVFP4/BF16 tensors take a dequantize path). For buffer placement
#     and KV sizes use tools/probes/gateway-load-probe.sh instead.
#   * cleanup is `pkill -9 -x llama-bench`: a `-f "$(basename "$EXE")"` pattern also matches this
#     script's own command line, so the trap kills the script and the run ends 137 with no `CLEAN`.
#
# Run these serially. On this unified-memory box a second GPU stack alongside the live backend is the
# measured device-loss scenario (AGENTS §1 C).
set -uo pipefail

EXE=${1:?usage: bench-build.sh <llama-bench> <model.gguf> <load-mode> <tag>}
MODEL=${2:?missing model path}
LM=${3:-mlock}
TAG=${4:-bench}
NGL=${NGL:-99}
FA=${FA:-on}
B=${B:-2048}
UB=${UB:-512}
CTK=${CTK:-q8_0}
CTV=${CTV:-q8_0}
THREADS=${THREADS:-16}
DEPTH=${DEPTH:-24576}
PP=${PP:-512,2048,8192}
NG=${NG:-128}
TIMEOUT=${TIMEOUT:-260}
LOGDIR=${LOGDIR:-/data0/dev/rust/mai-server-vibe/tmp}
mkdir -p "$LOGDIR"

cleanup() { pkill -9 -x llama-bench 2>/dev/null; }
trap cleanup EXIT INT TERM

export GGML_VK_VISIBLE_DEVICES=0
export RADV_PERFTEST=nogttspill
mem() { awk '/^MemAvailable/{printf "%.2f", $2/1048576}' /proc/meminfo; }

echo "tag=$TAG exe=$EXE model=$MODEL lm=$LM ngl=$NGL fa=$FA ${CTK}/${CTV} depth=$DEPTH"
echo "MemAvailable before: $(mem) GiB"
timeout -k 10 "$TIMEOUT" "$EXE" -m "$MODEL" -ngl "$NGL" -lm "$LM" -fa "$FA" \
  -b "$B" -ub "$UB" -ctk "$CTK" -ctv "$CTV" -t "$THREADS" -r 1 --no-warmup \
  -p "$PP" -n "$NG" -d "$DEPTH" -o md 2> "$LOGDIR/bench-$TAG.log"
echo "MemAvailable after: $(mem) GiB"
echo "=== device / capability lines ==="
grep -nE "Found .* devices|Device 0|fp16|bf16|fp4|Wave Size|VMM|uma|rebar" "$LOGDIR/bench-$TAG.log" | head -6
echo "=== errors, if any ==="
grep -nE "ERROR|Error|not enough|Unsupported|assert|out of memory|DeviceLost" "$LOGDIR/bench-$TAG.log" | head -10
echo "=== log tail ==="
tail -3 "$LOGDIR/bench-$TAG.log" | cut -c1-160

cleanup
trap - EXIT INT TERM
pgrep -x llama-bench >/dev/null && echo "NOT CLEAN" || echo "CLEAN"
