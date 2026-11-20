#!/usr/bin/env python3
"""P3.3 cold-box arm — ngram-simple vs no speculation on the 104 GiB Flash-Next at 262144.

Two phases:
  A. start a spare-port gateway, ask it for the agent, and capture the **exact** llama-server argv
     production spawns for it (so the arms below are measured on the real configuration, not a
     hand-typed copy), then stop the gateway.
  B. run llama-server directly with that argv, once per arm ('none', 'ngram-simple'), measure
     prose + structured decode and prefill, append to archive/evidence/p33.csv.

Every process this script starts is killed in the finally block.
"""
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = "/data0/dev/rust/mai-server-vibe"
EXAM = "/data0/dev/qwen38_flash_next_examination"
AGENT = os.environ.get("P33_AGENT", "qwen3.8-flash-next-ud-q4-k-xl-262k-cq8")
TAG = os.environ.get("P33_TAG", "coldbox")
GW_PORT, LLM_PORT, EMB_PORT, ARM_PORT = 18443, 11999, 11998, 11443
LOG_DIR = f"{EXAM}/archive/evidence"
CSV = f"{LOG_DIR}/p33.csv"

PROSE = ("Write a factual, detailed technical explanation of how a unified-memory APU schedules "
         "mixture-of-experts inference, addressing bandwidth, kernel occupancy and prefill.") * 3
STRUCTURED = ('{"tool":"search","query":"llama.cpp speculative decoding","filters":{"year":2026,'
              '"tags":["llm","gpu","vulkan"]},"limit":20},') * 6

procs = []


def post(url, body, timeout=1800):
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
    """The llama-server the gateway spawned, as an argv list."""
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except Exception:
            continue
        argv = [a.decode(errors="replace") for a in raw if a]
        if argv and "llama-server" in argv[0] and f"--port" in argv:
            i = argv.index("--port")
            if i + 1 < len(argv) and argv[i + 1] == str(LLM_PORT):
                return argv
    return None


def measure(arm_extra, arm_label):
    argv = [a for a in ARGV]
    i = argv.index("--port")
    argv[i + 1] = str(ARM_PORT)
    argv += arm_extra
    log = f"{LOG_DIR}/p33_{arm_label}.log"
    print(f"[arm {arm_label}] spawning llama-server (MemAvailable {free_gib():.0f} GiB)", flush=True)
    p = subprocess.Popen(argv, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    procs.append(p)
    base = f"http://127.0.0.1:{ARM_PORT}"
    try:
        if not wait_url(f"{base}/health", 900, lambda b: b'"ok"' in b):
            print(f"[arm {arm_label}] FAILED: /health never answered; tail of log:")
            print("".join(open(log, errors="ignore").readlines()[-25:]))
            return None
        t0 = time.time()
        post(f"{base}/completion", {"prompt": "warmup", "n_predict": 64, "temperature": 0})
        load_s = time.time() - t0
        res = {}
        for name, prompt in (("prose", PROSE), ("structured", STRUCTURED)):
            runs = [post(f"{base}/completion",
                         {"prompt": prompt, "n_predict": 200, "temperature": 0,
                          "ignore_eos": True, "cache_prompt": True})["timings"]
                    ["predicted_per_second"] for _ in range(2)]
            res[name] = statistics.median(runs)
        pp = post(f"{base}/completion", {"prompt": PROSE, "n_predict": 1,
                                         "temperature": 0, "cache_prompt": False})["timings"]
        acc = ""
        try:
            for line in reversed(open(log, errors="ignore").read().splitlines()):
                if "acceptance" in line or "n_accept" in line or "n_drafted" in line:
                    acc = line.split("|")[-1].strip()[:40]
                    break
        except Exception:
            pass
        with open(CSV, "a") as fh:
            fh.write(f"{arm_label},{res['prose']:.2f},{res['structured']:.2f},"
                     f"{pp['prompt_per_second']:.1f},\"{acc}\"\n")
        print(f"[arm {arm_label}] prose {res['prose']:.2f}  structured {res['structured']:.2f}  "
              f"prefill {pp['prompt_per_second']:.1f}  first-request {load_s:.1f}s  {acc}", flush=True)
        return res
    finally:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            pass
        for _ in range(40):
            if p.poll() is not None:
                break
            time.sleep(0.5)
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
        p.wait()
        time.sleep(3)
        print(f"[arm {arm_label}] torn down, MemAvailable {free_gib():.0f} GiB", flush=True)


os.chdir(ROOT)
os.makedirs(LOG_DIR, exist_ok=True)
if not os.path.exists(CSV):
    with open(CSV, "w") as fh:
        fh.write("arm,tg_prose,tg_structured,pp,accept\n")

ARMS_ONLY = "--arms-only" in sys.argv
ARGV = None
try:
    if ARMS_ONLY:
        # phase A already ran: reuse the captured production argv (it is the ground truth)
        ARGV = open(f"{LOG_DIR}/p33_{TAG}_argv.txt").read().split()
        print("[B] reusing the captured production argv", flush=True)
    else:
        print(f"[A] starting the gateway on :{GW_PORT} (LLM :{LLM_PORT}) "
              f"with {free_gib():.0f} GiB available", flush=True)
        gw = subprocess.Popen(
            ["target/release/gw-server", "--no-https", "--port", str(GW_PORT),
             "--override-host-ip", "127.0.0.1", "--api-key", "none",
             "--llamacpp-llm-port", str(LLM_PORT),
             "--llamacpp-embeddings-port", str(EMB_PORT),
             "--no-default-embedding-startup", "--kv-cache-profiles", "4",
             "--kv-cache-persistence-location", "none",
             "--memfree-reserve-gib", "6", f"--{os.environ.get('P33_BACKEND', 'vulkan')}"],
            stdout=open("/tmp/p33-gateway.log", "w"), stderr=subprocess.STDOUT,
            start_new_session=True)
        procs.append(gw)
        if not wait_url(f"http://127.0.0.1:{GW_PORT}/v1/models", 120):
            raise RuntimeError("gateway never answered; see /tmp/p33-gateway.log")

        print("[A] asking the gateway for the agent (this loads it, which is the point)", flush=True)
        body = {"model": AGENT, "messages": [{"role": "user", "content": "say ok"}],
                "max_tokens": 4, "stream": False, "temperature": 0}
        try:
            ans = post(f"http://127.0.0.1:{GW_PORT}/slot-1/api/v1/chat/completions", body, 1800)
            print("[A] answer:", json.dumps(ans.get("choices", [{}])[0].get("message", {}))[:120],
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
            raise RuntimeError("could not read the spawned llama-server argv")
        print("[A] captured production argv:", flush=True)
        print("    " + " ".join(ARGV), flush=True)
        with open(f"{LOG_DIR}/p33_{TAG}_argv.txt", "w") as fh:
            fh.write(" ".join(ARGV) + "\n")

        print("[A] stopping the gateway (SIGTERM: saves + stops both backends)", flush=True)
        gw.send_signal(signal.SIGTERM)
        try:
            gw.wait(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(gw.pid), signal.SIGKILL)
            gw.wait()
        time.sleep(5)
        leftover = capture_argv()
        print("[A] llama-server left on the LLM port:", "NO" if leftover is None else "YES",
              flush=True)
        print(f"[A] MemAvailable after teardown: {free_gib():.0f} GiB", flush=True)

    # the gateway spawns the binary relative to LLAMACPP_EXECDIR_LLM; resolve it for a direct run
    if not ARGV[0].startswith("/"):
        ARGV[0] = os.path.normpath(os.path.join("/data0/inference/llama.cpp", ARGV[0]))

    for label, extra in ((f"{TAG}-none", []),
                         (f"{TAG}-ngram", ["--spec-type", "ngram-simple"])):
        measure(extra, label)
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