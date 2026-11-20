#!/usr/bin/env python3
"""P6.3 / §29e — the clean collision run: drop the SD body, then chat, and let both live.

No teardown until the end. Answers, in order:
  1. does the orphan `sd-cli` keep rendering after the body is dropped?   (how long, RSS)
  2. is the pool released (is a chat request admitted next to it)?
  3. does the chat *succeed*, and does the render survive it?
  4. did the render produce its output file at all?
"""
import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

ROOT = "/data0/dev/rust/mai-server-vibe"
GW_PORT, LLM_PORT, EMB_PORT = 18443, 11999, 11998
SD_CONFIG = os.environ.get("SD_CONFIG", "zimageturbo")
SIZE = int(os.environ.get("SD_SIZE", "2048"))
OUT = "/data0/dev/qwen38_flash_next_examination/archive/evidence/p63-collide-clean.txt"


def free_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


def sd_pids():
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except Exception:
            continue
        if raw and b"sd-cli" in raw[0]:
            out.append(int(pid))
    return out


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT, "a") as fh:
        fh.write(line + "\n")


os.chdir(ROOT)
with open(OUT, "a") as fh:
    fh.write(f"\n=== clean collide run {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
             f"size={SIZE} available={free_gib():.0f} GiB ===\n")

gw = None
try:
    log(f"gateway on :{GW_PORT}, {free_gib():.0f} GiB available")
    gw = subprocess.Popen(
        ["target/release/gw-server", "--no-https", "--port", str(GW_PORT),
         "--override-host-ip", "127.0.0.1", "--api-key", "none",
         "--llamacpp-llm-port", str(LLM_PORT),
         "--llamacpp-embeddings-port", str(EMB_PORT),
         "--no-default-embedding-startup", "--kv-cache-profiles", "4",
         "--kv-cache-persistence-location", "none",
         "--memfree-reserve-gib", "6", "--vulkan"],
        stdout=open("/tmp/p63-clean-gateway.log", "w"), stderr=subprocess.STDOUT,
        start_new_session=True)
    for _ in range(60):
        try:
            urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{GW_PORT}/v1/models",
                headers={"Authorization": "Bearer none"}), timeout=5).read()
            break
        except Exception:
            time.sleep(2)

    # warm the chat path once, so the borrow has a profile to save
    req = urllib.request.Request(
        f"http://127.0.0.1:{GW_PORT}/api/v1/chat/completions",
        data=json.dumps({"messages": [{"role": "user", "content": "say ok"}],
                         "max_tokens": 2, "stream": False, "temperature": 0}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        r.read()
    log(f"chat model served ({free_gib():.0f} GiB available)")

    if os.environ.get("SD_CONTROL"):
        log(f"CONTROL: a complete render at {SIZE}x{SIZE}, nothing else running")
        t0 = time.time()
        req = urllib.request.Request(
            f"http://127.0.0.1:{GW_PORT}/api/sd/{SD_CONFIG}",
            data=json.dumps({"prompt": "a red bicycle leaning on a brick wall, studio light",
                             "width": SIZE, "height": SIZE}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                body = r.read()
            log(f"CONTROL: finished in {time.time() - t0:.0f}s, {len(body)} B, "
                f"tail {body[-140:]!r}")
        except Exception as e:
            log(f"CONTROL: failed after {time.time() - t0:.0f}s: {e}")
        out_png = os.path.join(ROOT, "sd_temp_out.png")
        log("CONTROL: output file " + (f"{os.path.getsize(out_png)} B" if os.path.exists(out_png)
                                       else "MISSING"))
        raise SystemExit(0)

    # the drop
    s = socket.create_connection(("127.0.0.1", GW_PORT), timeout=30)
    payload = json.dumps({"prompt": "a red bicycle leaning on a brick wall, studio light",
                          "width": SIZE, "height": SIZE}).encode()
    s.sendall((f"POST /api/sd/{SD_CONFIG} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               f"Authorization: Bearer none\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(payload)}\r\n\r\n").encode() + payload)
    first = s.recv(400)
    time.sleep(5)
    s.close()
    dropped = time.time()
    log(f"body dropped ({first[:60]!r}); sd-cli pids {sd_pids()}")

    time.sleep(30)
    log(f"+30s: sd-cli {sd_pids()} alive, available {free_gib():.0f} GiB -> sending the chat")

    # the chat, waited on in full — no teardown anywhere near it
    req = urllib.request.Request(
        f"http://127.0.0.1:{GW_PORT}/api/v1/chat/completions",
        data=json.dumps({"messages": [{"role": "user", "content": "reply with the word ok"}],
                         "max_tokens": 8, "stream": False, "temperature": 0}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            body = r.read().decode()
        log(f"RESULT 3: chat 200 after {time.time() - t0:.1f}s: {body[:180]}")
    except urllib.error.HTTPError as e:
        detail = e.read().decode()[:300]
        log(f"RESULT 3: chat {e.code} after {time.time() - t0:.1f}s: {detail}")
    except Exception as e:
        log(f"RESULT 3: chat failed after {time.time() - t0:.1f}s: {e}")

    alive = sd_pids()
    log(f"right after the chat: sd-cli {alive} "
        f"{'ALIVE' if alive else 'GONE'}, available {free_gib():.0f} GiB")

    # let the render run to its own end (or 10 min), no interference
    t0 = time.time()
    while time.time() - t0 < 600:
        if not sd_pids():
            log(f"RESULT 1/4: sd-cli exited on its own {time.time() - dropped:.0f}s after the "
                f"drop ({time.time() - t0:.0f}s after the chat)")
            break
        time.sleep(5)
    else:
        log(f"RESULT 1: sd-cli STILL RUNNING {time.time() - dropped:.0f}s after the drop")

    out_png = os.path.join(ROOT, "sd_temp_out.png")
    if os.path.exists(out_png):
        st = os.stat(out_png)
        log(f"RESULT 4: output written, {st.st_size} B, mtime {time.strftime('%H:%M:%S', time.localtime(st.st_mtime))}")
    else:
        log("RESULT 4: no output file - the render never completed")
finally:
    log("teardown")
    if gw is not None and gw.poll() is None:
        gw.send_signal(signal.SIGTERM)
        try:
            gw.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(gw.pid), signal.SIGKILL)
            gw.wait()
    for pid in sd_pids():
        log(f"  killing leftover sd-cli {pid}")
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(4)
    log(f"final: available {free_gib():.0f} GiB, sd-cli {sd_pids()}")
    print("CLEAN", flush=True)