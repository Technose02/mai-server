#!/usr/bin/env python3
"""B3 live verification — the same collision that killed the render under B1.

Sequence: gateway up → warm chat → start a 1024² render → drop its SSE body after 5 s →
send a chat request and wait. Under B1 the chat was admitted, loaded a model next to the
render and the render died. Under B3 the chat must WAIT until `sd-cli` is gone.

The sampler records, every second, whether `sd-cli` and `llama-server` are alive — the
invariant is "never both": no model may load while the renderer runs.
"""
import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

ROOT = "/data0/dev/rust/mai-server-vibe"
GW_PORT, LLM_PORT, EMB_PORT = 18443, 11999, 11998
SD_CONFIG = "zimageturbo"
SIZE = 1024
OUT = "/data0/dev/qwen38_flash_next_examination/archive/evidence/b3-verify.txt"

stop = threading.Event()
samples = []


def procs(needle):
    n = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read()
        except Exception:
            continue
        if needle.encode() in raw and f"--port\x00".encode() in raw:
            n.append(int(pid))
        elif needle == "sd-cli" and b"sd-cli" in raw:
            n.append(int(pid))
    return n


def free_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT, "a") as fh:
        fh.write(line + "\n")


def sampler():
    while not stop.is_set():
        samples.append((time.time(), len(procs("sd-cli")),
                        len(procs("llama-server")), round(free_gib())))
        time.sleep(1)


os.chdir(ROOT)
with open(OUT, "a") as fh:
    fh.write(f"\n=== B3 verify {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n")

gw = None
try:
    gw = subprocess.Popen(
        ["target/release/gw-server", "--no-https", "--port", str(GW_PORT),
         "--override-host-ip", "127.0.0.1", "--api-key", "none",
         "--llamacpp-llm-port", str(LLM_PORT),
         "--llamacpp-embeddings-port", str(EMB_PORT),
         "--no-default-embedding-startup", "--kv-cache-profiles", "4",
         "--kv-cache-persistence-location", "none",
         "--memfree-reserve-gib", "6", "--vulkan"],
        stdout=open("/tmp/b3-gateway.log", "w"), stderr=subprocess.STDOUT,
        start_new_session=True)
    for _ in range(60):
        try:
            urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{GW_PORT}/v1/models",
                headers={"Authorization": "Bearer none"}), timeout=5).read()
            break
        except Exception:
            time.sleep(2)
    log(f"gateway up, {free_gib():.0f} GiB available")

    def chat(prompt="say ok", timeout=900):
        req = urllib.request.Request(
            f"http://127.0.0.1:{GW_PORT}/api/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": prompt}],
                             "max_tokens": 4, "stream": False, "temperature": 0}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return 200, time.time() - t0, r.read().decode()[:120]
        except urllib.error.HTTPError as e:
            return e.code, time.time() - t0, e.read().decode()[:200]

    code, secs, body = chat()
    log(f"warm chat: {code} in {secs:.1f}s")

    s = socket.create_connection(("127.0.0.1", GW_PORT), timeout=30)
    payload = json.dumps({"prompt": "a red bicycle leaning on a brick wall",
                          "width": SIZE, "height": SIZE}).encode()
    s.sendall((f"POST /api/sd/{SD_CONFIG} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               f"Authorization: Bearer none\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(payload)}\r\n\r\n").encode() + payload)
    s.recv(400)
    time.sleep(5)
    s.close()
    dropped = time.time()
    log(f"render started, body dropped; sd-cli={len(procs('sd-cli'))}")

    threading.Thread(target=sampler, daemon=True).start()

    time.sleep(10)
    log(f"asking for a chat while the orphan renders (sd-cli={len(procs('sd-cli'))})")
    chat_t0 = time.time()
    code, secs, body = chat("reply with the word ok")
    log(f"chat returned {code} after {secs:.1f}s: {body[:120]}")

    stop.set()
    time.sleep(1)
    both = [s for s in samples if s[1] > 0 and s[2] > 0]
    log(f"samples: {len(samples)}; seconds where sd-cli AND llama-server were alive: {len(both)}")
    log(f"sd-cli ran {max((s[0] for s in samples if s[1] > 0), default=dropped) - dropped:.0f}s "
        f"after the drop")
    log(f"chat latency {secs:.1f}s vs render-remaining "
        f"{(max((s[0] for s in samples if s[1] > 0), default=dropped) - chat_t0):.1f}s")
    log("VERDICT: " + ("PASS - no model loaded next to the renderer"
                       if not both else f"FAIL - overlap in {len(both)} samples"))
finally:
    stop.set()
    if gw is not None and gw.poll() is None:
        gw.send_signal(signal.SIGTERM)
        try:
            gw.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(gw.pid), signal.SIGKILL)
            gw.wait()
    for needle in ("sd-cli", "llama-server"):
        for pid in procs(needle):
            try:
                os.kill(pid, signal.SIGKILL)
                log(f"killed leftover {needle} {pid}")
            except Exception:
                pass
    time.sleep(3)
    log(f"final: available {free_gib():.0f} GiB, sd-cli={len(procs('sd-cli'))}, "
        f"llama-server={len(procs('llama-server'))}")
    print("CLEAN", flush=True)