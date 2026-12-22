# Versioned llama.cpp build trees — the tooling

Canonical copies. The working copies live next to the checkout
(`/data0/inference/llama.cpp/build_*_versioned.sh`, `deps_vulkan.sh`) because they must run from
the repo root; these are tracked so a future session can reinstall them:

```bash
cp tools/llama-build/*.sh /data0/inference/llama.cpp/
```

`build_vulkan.sh` / `build_rocm.sh` in the checkout are **upstream's** and are deliberately left
untouched — they do `git pull` + `rm -rf ./build-*`, which is exactly how a good tree gets lost.

## Two failure modes found on the first real run (2026-11-19), both fixed

1. **`UI: missing required asset(s): bundle[hash].js …`** — `tools/ui/dist` is **gitignored**
   (`tools/ui/.gitignore`), so a fresh `git worktree` has no UI assets, and `LLAMA_BUILD_UI`
   defaults to **OFF**: CMake then only *validates* and fails. The script now reuses a sibling
   tree's `tools/ui/dist` (fast, offline) and always passes `-DLLAMA_BUILD_UI=ON`, so a missing dist
   is built via npm instead of being fatal.
2. **Silent death right after the worktree step** — `set -o pipefail` + `ls` on a non-matching glob
   made the `SIBLING="$(ls … | head -1)"` assignment exit non-zero, and `set -e` killed the script
   with no message. It is now `{ ls … || true; } | head -1`.

Also: `git fetch --tags --prune origin` runs first (read-only for the working tree; the old scripts'
`git pull` moved the checkout, which this one never does), `--no-fetch` for offline builds, and an
existing directory without `bin/llama-server` is reported as an incomplete tree instead of being
silently accepted.

## What the scripts do (design §8d)

* build **one tree per commit**: `build-vulkan-<sha10>/`, `build-rocm-<sha10>/`;
* build from a detached `git worktree` (the operator's checkout is never touched);
* never rebuild in place and never delete an existing tree (idempotent: exists → exit 0);
* after the build, **verify the tree is self-contained**: every `libllama*`/`libggml*`/`libmtmd*`
  that `ldd bin/llama-server` reports must resolve *inside* the tree. This matters because
  `llama-server` is a ~17 kB stub and its `RUNPATH` is the absolute build directory — copying the
  stub elsewhere would silently load the original tree's libs;
* append a row to `builds.csv` (date, sha, backend, path, `--version`, bytes).

Flags verified against the source on 2026-11-19: `VULKAN_AMD_COMPAT` and `GGML_HIP_ROCWMMA_FATTN`
no longer exist upstream (no `option()`, no source reference) and are dropped;
`HIP_LAUNCH_BLOCKING=1` is a debug switch and is dropped from the build; `HSA_OVERRIDE_GFX_VERSION`
is no longer set (gfx1151 is native on ROCm 10.2); `BUILD_SHARED_LIBS` is
passed explicitly (upstream now defaults it ON on Linux) so a default change cannot silently switch
the shape.

## The upgrade runbook

```bash
cd /data0/inference/llama.cpp && git fetch                      # note the target sha
./build_vulkan_versioned.sh <sha> && ./build_rocm_versioned.sh <sha>

cd /data0/dev/qwen38_flash_next_examination
./bench_profiles.py --profile qwen3.8-flash-next-ud-q4-k-xl-262k-cq8 \
    --executable /data0/inference/llama.cpp/build-rocm-<sha>/bin/llama-server --gate
#   ... same for the bench set; >5 % decode loss on any of them = do not swap

python3 apply_profile_configs.py --executable /data0/inference/llama.cpp/build-rocm-<sha>/bin/llama-server
```

Old KV blobs are refused by the manifest's `llama_build`, so the first requests after a swap
re-prefill — expected, not a fault.
