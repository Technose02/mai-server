#!/usr/bin/env python3
"""R5 / PLAN §8-5 — how big is a kolibri slot blob, and what do SWA checkpoints add?

Two arms, one load each, both on the **production argv** for the agent (captured from a real
gateway spawn in phase A, exactly like the P3.3 job):

  default   — whatever `--ctx-checkpoints` default the build has (the shipped shape)
  zero      — `--ctx-checkpoints 0`

Per arm: prefill a ~4k-token prompt, `POST /slots/0?action=save`, and stat the blob. Reported
against the pure KV size llama.cpp prints at load, so "blob vs KV" is the answer to §8-5.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = "/data0/dev/rust/mai-server-vibe"
EXAM = "/data0/dev/qwen38_flash_next_examination"
AGENT = "kolibri-1-q8"
GW_PORT, LLM_PORT, EMB_PORT, ARM_PORT = 18443, 11999, 11998, 11443
LOG_DIR = f"{EXAM}/archive/evidence"
KV_DIR = "/tmp/r5-kolibri-kv"
OUT = f"{LOG_DIR}/r5-kolibri.txt"

procs = []


def post(url, body, timeout=2400):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(url, timeout=5):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def wait_url(url, secs, ok=None):
    end = time.time() + secs
    while time.time() < end:
        try:
            body = get(url)
            if ok is None or ok(body):
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def free_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


def capture_argv():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except Exception:
            continue
        argv = [a.decode(errors="replace") for a in raw if a]
        if argv and "llama-server" in argv[0] and "--port" in argv:
            i = argv.index("--port")
            if i + 1 < len(argv) and argv[i + 1] == str(LLM_PORT):
                return argv
    return None


def kv_size_from_log(path):
    """The build prints the KV it allocated: 'llama_kv_cache: size = 8704.00 MiB (16 layers)'."""
    best = []
    try:
        for line in open(path, errors="ignore"):
            m = re.search(r"size =\s*([0-9.]+) MiB\s*\((\d+) layers\)", line)
            if m:
                best.append((float(m.group(1)), int(m.group(2)), line.strip()[:150]))
    except Exception:
        pass
    return best[-1] if best else None


def swa_lines(path):
    out = []
    try:
        for line in open(path, errors="ignore"):
            if re.search(r"n_swa|swa_full|sliding|checkpoint", line, re.I):
                out.append(line.strip()[:160])
    except Exception:
        pass
    return out[-6:]


def save_slot(base, name):
    t0 = time.time()
    ans = post(f"{base}/slots/0?action=save", {"filename": name}, 1800)
    return ans, time.time() - t0


def measure(label, extra, prompt):
    argv = [a for a in ARGV]
    argv[argv.index("--port") + 1] = str(ARM_PORT)
    argv += ["--slot-save-path", KV_DIR] + extra
    log = f"{LOG_DIR}/r5_{label}.log"
    print(f"[arm {label}] spawning (MemAvailable {free_gib():.0f} GiB)", flush=True)
    p = subprocess.Popen(argv, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    procs.append(p)
    base = f"http://127.0.0.1:{ARM_PORT}"
    try:
        if not wait_url(f"{base}/health", 1200, lambda b: b'"ok"' in b):
            print(f"[arm {label}] FAILED: no /health; log tail:")
            print("".join(open(log, errors="ignore").readlines()[-20:]))
            return
        t0 = time.time()
        r = post(f"{base}/completion", {"prompt": prompt, "n_predict": 1, "temperature": 0,
                                        "cache_prompt": False})
        prefill = r["timings"]
        n_prompt = prefill["prompt_n"]
        print(f"[arm {label}] prefilled {n_prompt} tokens in {time.time() - t0:.0f}s "
              f"({prefill.get('prompt_per_second', 0):.0f} t/s)", flush=True)

        name = f"{label}{TAG}.slot"
        ans, save_s = save_slot(base, name)
        path = os.path.join(KV_DIR, name)
        size = os.path.getsize(path) if os.path.exists(path) else -1
        kv = kv_size_from_log(log)
        kv_gib = kv[0] / 1024 if kv else 0.0
        print(f"[arm {label}] saved in {save_s:.1f}s: {size / 2**30:.3f} GiB blob "
              f"({ans.get('n_saved')} tokens written, {ans.get('timings', {}).get('save_ms')} ms); "
              f"KV allocated at load: {kv_gib:.2f} GiB {kv[2] if kv else ''}", flush=True)
        with open(OUT, "a") as fh:
            fh.write(f"{label}{TAG},{n_prompt},{size},{size / 2**30:.4f},{kv_gib:.3f},"
                     f"{save_s:.1f},{ans.get('n_saved')}\n")
        for line in swa_lines(log):
            print(f"[arm {label}] log: {line}", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            pass
        for _ in range(60):
            if p.poll() is not None:
                break
            time.sleep(0.5)
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
        p.wait()
        time.sleep(4)
        print(f"[arm {label}] torn down, MemAvailable {free_gib():.0f} GiB", flush=True)


os.chdir(ROOT)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(KV_DIR, exist_ok=True)
if not os.path.exists(OUT):
    with open(OUT, "w") as fh:
        fh.write("arm,n_prompt,blob_bytes,blob_gib,kv_gib_at_load,save_s,n_saved\n")

# repetitive-but-varied prose so prefill is honest and the KV is real; R5_STEPS sets the size
STEPS = int(os.environ.get("R5_STEPS", "260"))
TAG = os.environ.get("R5_TAG", "")
PROMPT = ("".join(f"Step {i}: the runner reads the configuration, validates the slot name, and "
                  f"writes the checkpoint file before the next pass begins. " for i in range(STEPS)))

ARMS_ONLY = "--arms-only" in sys.argv
ARGV = None
try:
    if ARMS_ONLY:
        ARGV = open(f"{LOG_DIR}/r5_kolibri_argv.txt").read().split()
        print(f"[B] reusing the captured argv; {STEPS} steps ~ {len(PROMPT)//4} tokens", flush=True)
        if not ARGV[0].startswith("/"):
            ARGV[0] = os.path.normpath(os.path.join("/data0/inference/llama.cpp", ARGV[0]))
        measure("default", [], PROMPT)
        measure("zero", ["--ctx-checkpoints", "0"], PROMPT)
        raise SystemExit(0)
    print(f"[A] gateway on :{GW_PORT} (LLM :{LLM_PORT}) with persistence, "
          f"{free_gib():.0f} GiB available", flush=True)
    gw = subprocess.Popen(
        ["target/release/gw-server", "--no-https", "--port", str(GW_PORT),
         "--override-host-ip", "127.0.0.1", "--api-key", "none",
         "--llamacpp-llm-port", str(LLM_PORT),
         "--llamacpp-embeddings-port", str(EMB_PORT),
         "--no-default-embedding-startup", "--kv-cache-profiles", "4",
         "--kv-cache-persistence-location", KV_DIR,
         "--memfree-reserve-gib", "6", "--vulkan"],
        stdout=open("/tmp/r5-gateway.log", "w"), stderr=subprocess.STDOUT,
        start_new_session=True)
    procs.append(gw)
    if not wait_url(f"http://127.0.0.1:{GW_PORT}/v1/models", 120):
        raise RuntimeError("gateway never answered; see /tmp/r5-gateway.log")
    print("[A] asking the gateway for kolibri (the load is the point)", flush=True)
    body = {"model": AGENT, "messages": [{"role": "user", "content": "say ok"}],
            "max_tokens": 2, "stream": False, "temperature": 0}
    try:
        ans = post(f"http://127.0.0.1:{GW_PORT}/slot-1/api/v1/chat/completions", body, 2400)
        print("[A] answer:", json.dumps(ans.get("choices", [{}])[0].get("message", {}))[:100],
              flush=True)
    except Exception as e:
        detail = ""
        try:
            detail = e.read().decode()[:400]
        except Exception:
            pass
        raise RuntimeError(f"gateway request failed: {e} {detail}")
    ARGV = capture_argv()
    if not ARGV:
        raise RuntimeError("no llama-server argv found")
    print("[A] production argv:", flush=True)
    print("    " + " ".join(ARGV), flush=True)
    with open(f"{LOG_DIR}/r5_kolibri_argv.txt", "w") as fh:
        fh.write(" ".join(ARGV) + "\n")
    gw.send_signal(signal.SIGTERM)
    try:
        gw.wait(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(gw.pid), signal.SIGKILL)
        gw.wait()
    time.sleep(5)
    print("[A] llama-server left:", "NO" if capture_argv() is None else "YES", flush=True)
    print(f"[A] MemAvailable after teardown: {free_gib():.0f} GiB", flush=True)

    if not ARGV[0].startswith("/"):
        ARGV[0] = os.path.normpath(os.path.join("/data0/inference/llama.cpp", ARGV[0]))

    measure("default", [], PROMPT)
    measure("zero", ["--ctx-checkpoints", "0"], PROMPT)
finally:
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass
    time.sleep(2)
    print(f"[final] MemAvailable {free_gib():.0f} GiB", flush=True)
    print("CLEAN", flush=True)