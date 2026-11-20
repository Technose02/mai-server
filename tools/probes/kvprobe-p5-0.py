#!/usr/bin/env python3
"""P5.0 precondition probe: does a model-switch save/restore survive a *restart*?

3.2e (docs/unreviewed-areas.md §19c) proved the profile-only shape: same configuration,
`save p0` -> `restore p0`, no backend restart. The shape P5 leans on is different:

    save p0 (config A) -> stop A -> start B -> ... -> stop B -> start A -> restore p0__<keyA>

This script drives that shape through the gateway on one profile (`default`, the bare
`/api/v1/chat/completions` route), with two small models and live conversation histories
(each turn's real reply is appended, so every prefix is exactly what the model produced —
canned fixtures diverge on turn 1 and measure nothing; same method as kvprobe.sh / E3).

Phases
  A1   turns on model A until the slot is past --kv-cache-min-tokens
  B    turns on model B   (gateway: save p0__<keyA> *before* the stop, stop A, start B)
  A2   turns on model A   (gateway: save p0__<keyB>, stop B, start A, restore p0__<keyA>)

Readout, one JSON line per turn (plus stdout):
  prompt_tokens  = usage.prompt_tokens      (the whole prompt)
  re_prefilled   = usage.timings.prompt_n   (tokens actually evaluated this turn)
  slot_*         = GET /slots on the backend port (not proxied by the gateway)
Pass = the gateway log names `restore` of p0__<keyA>.slot after A reloads and A2 turn 1
re-prefills a small fraction of its prompt (3.2e: 135 of 2312).

Usage:
  kvprobe-p5-0.py --base http://127.0.0.1:11543 --key KEY --llm-port 11999 \
                  --out logs/kvprobe-p5-0-<ts>.jsonl \
                  [--a A-alias] [--b B-alias] [--a-turns 5] [--b-turns 2]
"""

import argparse
import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.request

# A long-ish seed passage so the first turn is already past the min-tokens gate, then short
# questions that keep the *prefix* identical from turn to turn.
SEED = (
    "Please keep the following reference passage in mind for this conversation; later I will "
    "ask you questions about it and you should answer from it, in one short sentence each.\n\n"
    "Lighthouses are towers built to warn ships away from coastlines, reefs and harbour mouths. "
    "The earliest known example is the Pharos of Alexandria, built in the third century before "
    "the common era and counted among the seven wonders of the ancient world. For most of their "
    "history lighthouses were manned: a keeper trimmed the wick, polished the lens, wound the "
    "clockwork that turned the optic, and logged the weather and every vessel that passed. The "
    "Fresnel lens, devised in the 1820s, gathered a weak flame into a narrow beam and made small "
    "burners visible many miles out. Kerosene replaced whale oil, electricity replaced kerosene, "
    "and automation in the twentieth century emptied the keepers out one station at a time. Each "
    "station has a signature, a character of flashes and colour called a characteristic, printed "
    "in lists of lights so a navigator can tell one headland from another. Fog signals were added "
    "where mist hid the light: bells, whistles, horns and later explosive devices detonated at "
    "timed intervals. Preservation societies now run many of the old towers as museums, and a few "
    "still function as aids to navigation, monitored remotely and serviced by helicopter. "
)

QUESTIONS = [
    "What did the keeper's clockwork do?",
    "What did the Fresnel lens change?",
    "Name one kind of fog signal.",
    "What is a 'characteristic' in this context?",
    "Who runs many old towers now?",
    "What replaced whale oil?",
]


def post(url, key, payload, timeout=None):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    # No wall-clock cap of our own (D20): a model load is a legitimate multi-minute wait.
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def slots(llm_port, key):
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{llm_port}/slots",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            s = json.loads(r.read().decode())
        return next((x for x in s if x.get("id") == 0), {}) if isinstance(s, list) else {}
    except Exception:
        return {}


def mem_avail_gib():
    try:
        out = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout
        return int(out.splitlines()[1].split()[6])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:11543")
    ap.add_argument("--key", required=True)
    ap.add_argument("--llm-port", type=int, default=11999)
    ap.add_argument("--out", required=True)
    ap.add_argument("--a", default="qwen3.8-27b-thinking-swift15-gsq-rco-iq3-32768")
    ap.add_argument("--b", default="qwen3.8-27b-byteshaped-small", help="comma-separated candidates; the first that answers one turn wins the detour")
    ap.add_argument("--a-turns", type=int, default=5)
    ap.add_argument("--b-turns", type=int, default=2)
    args = ap.parse_args()

    url = args.base + "/api/v1/chat/completions"
    started = time.time()
    hist_a = [{"role": "user", "content": SEED + "\n\n" + QUESTIONS[0]}]
    hist_b = []

    def turn(phase, alias, hist, question):
        hist = hist + [{"role": "user", "content": question}]
        t0 = time.time()
        try:
            resp = post(url, args.key, {"model": alias, "messages": hist, "stream": False})
            err = None
        except urllib.error.HTTPError as e:
            resp, err = {}, f"HTTP {e.code}: {e.read().decode()[:300]}"
        except Exception as e:  # connection refused while the backend reloads, etc.
            resp, err = {}, f"{type(e).__name__}: {e}"
        reply, reasoning = "", ""
        if not err:
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            reply = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            assistant = {"role": "assistant", "content": reply}
            if reasoning:
                assistant["reasoning_content"] = reasoning
            hist.append(assistant)
        t = (resp.get("usage") or {}).get("timings") or {}
        s = slots(args.llm_port, args.key)
        line = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "phase": phase,
            "alias": alias,
            "q": question[:48],
            "secs": round(time.time() - t0, 1),
            "error": err,
            "prompt_tokens": (resp.get("usage") or {}).get("prompt_tokens"),
            "re_prefilled": t.get("prompt_n"),
            "completion_tokens": (resp.get("usage") or {}).get("completion_tokens"),
            "slot_n_tokens": s.get("n_prompt_tokens"),
            "slot_cache": s.get("n_prompt_tokens_cache"),
            "slot_processed": s.get("n_prompt_tokens_processed"),
            "slot_ctx": s.get("n_ctx"),
            "hist_len": len(hist),
            "hist_hash": hashlib.sha256(json.dumps(hist, sort_keys=True).encode()).hexdigest()[:12],
            "mem_avail_gib": mem_avail_gib(),
        }
        with open(args.out, "a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        return hist, err is None

    with open(args.out, "w"):
        pass

    # --- phase A1: build a context on A -------------------------------------------
    h = hist_a
    q = QUESTIONS[1:]
    for i in range(min(args.a_turns, len(q))):
        h, _ok = turn("A1", args.a, h, q[i])

    # --- phase B: switch the profile's model (save A -> stop A -> start B) --------
    # A candidate whose process aborts costs ~60-80 s (4 deaths, then the gateway gives up),
    # so try the next one only while the job still has budget.
    hb = list(hist_b)
    bq = [
        "In one sentence: why do lighthouses still matter if GPS exists?",
        "In one sentence: what is the hardest weather for a lighthouse?",
        "In one sentence: name a famous lighthouse.",
    ]
    b_alias = None
    for candidate in [c for c in args.b.split(",") if c]:
        hb, ok = turn("B", candidate, hb, bq[0])
        if ok:
            b_alias = candidate
            break
        if time.time() - started > 170:
            print("{\"note\": \"no B candidate left and the job budget is nearly spent\"}", flush=True)
            break
    if b_alias:
        for i in range(1, min(args.b_turns, len(bq))):
            hb, _ok = turn("B", b_alias, hb, bq[i])

    # --- phase A2: return to A (save B -> stop B -> start A -> restore p0__<keyA>) --
    # Continue A's history exactly as it was left, so the restored prefix is a real prefix.
    h2 = h
    back = [
        "From the passage: what exactly did the keepers log?",
        "From the passage: which came first, the Fresnel lens or electricity in lighthouses?",
    ]
    for question in back:
        h2, _ok = turn("A2", args.a, h2, question)

    print("probe done ->", args.out)


if __name__ == "__main__":
    main()
