#!/usr/bin/env bash
# E3 live KV probe (KV-LOSS-FINDINGS §4) — per-turn JSONL capture.
#
# Usage: kvprobe.sh <run-id> <gateway-port> <api-key> <scenario> [llm-port]
#   (llm-port defaults to gateway-port; for this probe the LLM backend is on 11999)
#   scenario: aba      — 20 turns A, 3 turns B (unrelated), back to A
#             thinking — 6 turns A, 1 turn with reasoning_effort "none", back to A
#
# The conversation history is *live*: each turn's real assistant reply is
# appended, so every prefix is exactly what the model produced (canned
# fixtures would diverge on turn 1 and measure nothing).
#
# One JSON line per turn to logs/kvprobe-<run>.jsonl with the §4 metrics:
#   ts, scenario, phase, turn, conv, msgs_hash, msgs_len,
#   prompt_tokens, re_prefilled (timings.prompt_n), gen_tps,
#   slot_n_tokens, slot_cache, slot_processed, slot_ctx, is_processing,
#   mem_avail_gib, backend_rss_gib
set -euo pipefail

RUN_ID="${1:?run-id}"; PORT="${2:?port}"; KEY="${3:?api-key}"; SCENARIO="${4:?aba|thinking}"
LLM_PORT="${5:-$PORT}"
cd "$(dirname "$0")"
mkdir -p logs tmp
OUT="logs/kvprobe-${RUN_ID}.jsonl"
: > "$OUT"

MODEL="qwen3.8-27b-thinking-swift15-gsq-rco-iq3-cq8-max"
BASE="http://localhost:${PORT}"
PROBE="tmp/probe-${RUN_ID}"
mkdir -p "$PROBE"

backend_rss() {
    local pid
    pid=$(pgrep -f "llama-server --host localhost --port ${PORT}" | head -1 || true)
    if [[ -n "$pid" && -r "/proc/${pid}/status" ]]; then
        awk '/^VmRSS:/{printf "%.1f", $2/1048576}' "/proc/${pid}/status"
    else
        echo "null"
    fi
}
mem_avail() { free -g | awk 'NR==2{print $7}'; }

# turn <phase> <n> <conv-file> <question> [extra-json]
# Sends the question on the live history, records the §4 metrics, then appends
# [user question, real assistant reply] to the conversation file.
turn() {
    local phase="$1" n="$2" conv="$3" q="$4" extra="${5:-}"
    local resp
    resp=$(python3 - "$conv" "$MODEL" "$q" "${PORT}" "${KEY}" <<'PY'
import json, sys, subprocess
conv, model, q, port, key = sys.argv[1:6]
msgs = json.load(open(conv))
msgs.append({"role": "user", "content": q})
payload = json.dumps({"model": model, "messages": msgs, "stream": False})
out = subprocess.run(
    ["curl", "-sS", "-X", "POST",
     f"http://localhost:{port}/api/v1/chat/completions",
     "-H", f"Authorization: Bearer {key}",
     "-H", "Content-Type: application/json", "-d", payload],
    capture_output=True, text=True).stdout
sys.stdout.write(out)
PY
)

    local slots
    # /slots is a backend-only endpoint (the gateway does not proxy it) — the LLM backend
    # is on the gateway's llm port (11999 for this probe), same api key.
    slots=$(curl -sS "http://127.0.0.1:${LLM_PORT:-$PORT}/slots" -H "Authorization: Bearer ${KEY}" || echo '[]')

    printf '%s' "$resp" | python3 - "$OUT" "$SCENARIO" "$phase" "$n" "$conv" "$q" "$extra" \
        "${slots}" "${PORT}" "${KEY}" <<'PY'
import json, sys, hashlib, time, subprocess
out, scenario, phase, n, conv, q, extra = sys.argv[1:8]
slots_raw, port, key = sys.argv[8:11]
resp = json.loads(sys.stdin.read() or "{}")
slots = json.loads(slots_raw or "[]")
if not isinstance(slots, list):
    slots = []
slot = next((s for s in slots if s.get("id") == 0), {})
t = resp.get("usage", {}).get("timings", {})
line = {
    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "scenario": scenario, "phase": phase, "turn": int(n),
    "conv": conv.split("/")[-1],
    "q": q[:60],
    "msgs_len_before": json.load(open(conv)) and None,  # filled below
    "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
    "re_prefilled": t.get("prompt_n"),
    "gen_tps": (t.get("predicted_tokens") / t["predicted_time"]) if t.get("predicted_time") else None,
    "slot_n_tokens": slot.get("n_prompt_tokens"),
    "slot_cache": slot.get("n_prompt_tokens_cache"),
    "slot_processed": slot.get("n_prompt_tokens_processed"),
    "slot_ctx": slot.get("n_ctx"),
    "is_processing": slot.get("is_processing"),
}
# record the live history: append the question and the REAL assistant reply.
# On a thinking model the rendered prompt includes the reasoning block, so it
# must be echoed back (as `reasoning_content`) or every next turn diverges at the
# first assistant message (KV-LOSS-FINDINGS C2) - exactly the loss we are probing.
reply = ""
reasoning = ""
try:
    reply = resp["choices"][0]["message"]["content"] or ""
    reasoning = resp["choices"][0]["message"].get("reasoning_content") or ""
except Exception:
    pass
hist = json.load(open(conv))
entry = {"role": "assistant", "content": reply}
if reasoning:
    entry["reasoning_content"] = reasoning
hist.append({"role": "user", "content": q})
hist.append(entry)
json.dump(hist, open(conv, "w"))
line["reasoning_len"] = len(reasoning)
line["msgs_hash"] = hashlib.sha256(json.dumps(hist, sort_keys=True).encode()).hexdigest()[:16]
line["msgs_len_after"] = len(hist)
line.pop("msgs_len_before")
line["mem_avail_gib"] = int(subprocess.run(["free", "-g"], capture_output=True, text=True).stdout.splitlines()[1].split()[6])
pid = subprocess.run(["pgrep", "-f", f"llama-server --host localhost --port {port}"],
                     capture_output=True, text=True).stdout.split()
if pid and f"/proc/{pid[0]}/status" in __import__("os").listdir("/proc"):
    try:
        with open(f"/proc/{pid[0]}/status") as f:
            line["backend_rss_gib"] = round(int([l for l in f if l.startswith("VmRSS")][0].split()[1]) / 1048576, 1)
    except Exception:
        line["backend_rss_gib"] = None
else:
    line["backend_rss_gib"] = None
try:
    line.update(json.loads(extra))
except Exception:
    pass
open(out, "a").write(json.dumps(line) + "\n")
print(json.dumps(line))
PY
}

# live conversation files start empty; questions are generated per turn
: > "${PROBE}/a.json"; echo '[]' > "${PROBE}/a.json"
: > "${PROBE}/b.json"; echo '[]' > "${PROBE}/b.json"

qa() { # $1=topic $2=i
    echo "[${1}] Q${2}: a short factual question about ${1}. Answer in one sentence."
}

case "$SCENARIO" in
  aba)
    for i in $(seq 1 20); do
        turn A "$i" "${PROBE}/a.json" "$(qa lighthouses "$i")"
    done
    for i in $(seq 1 3); do
        turn B "$i" "${PROBE}/b.json" "$(qa "anglerfish anatomy" "$i")"
    done
    turn A-back 21 "${PROBE}/a.json" "$(qa lighthouses 21)"
    turn A-back 22 "${PROBE}/a.json" "$(qa lighthouses 22)"
    ;;
  thinking)
    for i in $(seq 1 6); do
        turn A "$i" "${PROBE}/a.json" "$(qa lighthouses "$i")"
    done
    turn A-think 7 "${PROBE}/a.json" "$(qa lighthouses 7)" '{"reasoning_effort": "none"}'
    # drop the think turn (A returns to its 12-message history), continue
    python3 - "${PROBE}/a.json" <<'PY'
import json, sys
f = sys.argv[1]
hist = json.load(open(f))
json.dump(hist[:-2], open(f, "w"))
PY
    turn A-back 8 "${PROBE}/a.json" "$(qa lighthouses 8)"
    ;;
  *) echo "unknown scenario $SCENARIO" >&2; exit 2 ;;
esac

echo "probe ${RUN_ID} (${SCENARIO}) done -> ${OUT}"
