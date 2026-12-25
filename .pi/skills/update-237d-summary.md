# Update 237d04487a (build 13708) — load-gate + build-vs-build A/B summary

New: `/data0/inference/llama.cpp/build-vulkan-237d04487a/bin/llama-server`. Serial, one GPU stack at a time. Raw log: `.pi/skills/update-llama-cpp/data/update-237d-results.log`. No `adopt.sh`, no catalogue edits.

| profile | probe (new build) | buffer | prose old→new | structured old→new | prefill old→new | prose delta | gate |
|---|---|---|---|---|---|---|---|
| bge-m3 | rc=0 | Vulkan0 577.23 MiB | embeddings profile: /v1/embeddings verified on new build (chat decode N/A by design) | - | - | - | adopted |
| embeddinggemma2 | rc=0 (argv extracted from gateway spawn log) | Vulkan0 261.05 MiB | embeddings profile: /v1/embeddings verified on new build (chat decode N/A by design) | - | - | - | adopted |
| flint-q8-cq8 | rc=0 | Vulkan0 40024.66 MiB | 54.78 -> 55.13 | 52.56 -> 53.18 | 355.7 -> 352.6 | +0.6 | gate passed |
| inkling-2-mini-gsq-rco-iq3-cq8 | rc=0 | Vulkan0 10001.15 MiB | 69.77 -> 71.50 | 72.68 -> 60.00 | 211.1 -> 222.4 | +2.5 | gate passed |
| inkling-2-mini-ud-q8-k-xl-cq8 | rc=0 | Vulkan0 20913.27 MiB | 19.72 -> 20.09 | 20.74 -> 19.76 | 145.2 -> 151.7 | +1.9 | gate passed |
| inkling-2-mini-uncensored-ad-q4-k-cq8 | rc=0 | Vulkan0 15279.27 MiB | 33.06 -> 33.85 | 33.50 -> 32.57 | 236.9 -> 245.3 | +2.4 | gate passed |
| muse-glimmer-1.5-30b-q8-0-1m-cq8 | rc=0 | Vulkan0 26865.92 MiB | 7.08 -> 7.12 | 7.06 -> 7.11 | 167.6 -> 168.3 | +0.6 | gate passed |
| muse-glimmer-1.5-30b-ud-q4-k-xl-1m-cq8 | rc=0 | Vulkan0 14225.66 MiB | 57.20 -> 56.51 | 57.85 -> 59.01 | 178.6 -> 179.3 | -1.2 | gate passed |
| muse-glimmer-1.5-30b-ud-q4-k-xl-262k-cq8 | rc=0 | Vulkan0 14225.66 MiB | 56.54 -> 57.16 | 57.51 -> 59.30 | 178.5 -> 176.6 | +1.1 | gate passed |
| muse-glimmer-1.5-30b-uncensored-q8-0-1m-cq8 | rc=0 | Vulkan0 26865.92 MiB | 7.00 -> 7.09 | 6.98 -> 7.02 | 163.8 -> 160.7 | +1.3 | gate passed |
| muse-glimmer-1.5-30b-uncensored-ud-q4-k-xl-1m-cq8 | rc=0 | Vulkan0 14225.66 MiB | 9.47 -> 9.52 | 55.86 -> 54.73 | 175.0 -> 175.3 | +0.5 | gate passed |
| muse-glimmer-1.5-30b-uncensored-ud-q4-k-xl-262k-cq8 | rc=0 | Vulkan0 14225.66 MiB | 9.47 -> 9.54 | 56.52 -> 54.96 | 176.1 -> 176.0 | +0.7 | gate passed |
| nemochonk-nano-95b-ud-q4-k-xl-1m-cq8 | rc=0 | Vulkan0 50075.49 MiB | 34.45 -> 34.75 | 32.97 -> 34.08 | 206.8 -> 226.1 | +0.9 | gate passed |
| nemochonk-nano-95b-ud-q4-k-xl-262k-cq8 | rc=0 | Vulkan0 50075.49 MiB | 34.25 -> 34.44 | 33.07 -> 33.95 | 206.1 -> 229.6 | +0.6 | gate passed |
| nemochonk-nano-95b-ud-q8-k-xl-1m-cq8 | rc=0 | Vulkan0 53782.37 MiB | 18.74 -> 19.90 | 18.70 -> 19.81 | 128.0 -> 140.3 | +6.2 | gate passed |
| qwen3.8-27b-byteshaped-cq8 | rc=0 | Vulkan0 11822.35 MiB | 23.74 -> 21.74 | 22.97 -> 20.96 | 136.9 -> 143.8 | -8.4 | GATE FAILED |
| qwen3.8-27b-gsq-rco-iq3-cq8 | rc=0 | Vulkan0 11159.69 MiB | 21.98 -> 20.61 | 31.34 -> 27.30 | 136.5 -> 133.1 | -6.3 | GATE FAILED |
| qwen3.8-27b-swift15-gsq-rco-iq3-cq8 | rc=0 | Vulkan0 11159.69 MiB | 23.83 -> 23.78 | 23.59 -> 24.51 | 135.2 -> 134.6 | -0.2 | gate passed |
| qwen3.8-27b-ud-q4-k-xl-cq8 | rc=0 | Vulkan0 16148.81 MiB | 22.77 -> 22.54 | 22.91 -> 22.47 | 188.5 -> 194.8 | -1.0 | gate passed |
| qwen3.8-27b-ud-q4-k-xl | rc=0 | Vulkan0 16148.81 MiB | 22.57 -> 22.64 | 22.09 -> 22.08 | 160.6 -> 164.0 | +0.3 | gate passed |
| qwen3.8-27b-ud-q8-k-xl | rc=0 | Vulkan0 28701.92 MiB | 14.04 -> 13.84 | 19.00 -> 19.00 | 137.8 -> 136.0 | -1.4 | gate passed |
| qwen3.8-27b-uncensored-q4-k-p-cq8 | rc=0 | Vulkan0 16400.57 MiB | 20.81 -> 20.77 | 22.76 -> 22.70 | 159.4 -> 162.1 | -0.2 | gate passed |
| qwen3.8-flash-next-ud-q4-k-xl-262k-cq8 | rc=0 (re-measured 2026-12-25 at full 262144 ctx) | Vulkan0 | 24.02 -> 24.10 (+0.3) | 23.65 -> 23.90 | 158.2 -> 160.1 | +0.3 | gate passed, adopted |
| qwen3-embedding-8B | rc=0 | Vulkan0 14434.06 MiB | 12.35 -> 13.31 | 12.30 -> 13.33 | 309.7 -> 310.4 | +7.8 | gate passed |
| qwen4-35b-a3b-gsq-rco-iq3-xxs-cq8 | rc=0 | Vulkan0 13373.37 MiB | 53.23 -> 54.79 | 50.79 -> 52.15 | 296.9 -> 291.5 | +2.9 | gate passed |
| qwen4-35b-a3b-uncensored-ad-q4-k-m-cq8 | rc=0 | Vulkan0 21963.00 MiB | 44.29 -> 44.52 | 43.15 -> 43.37 | 313.4 -> 305.9 | +0.5 | gate passed |
| ternary-bonsai-2.5-27b-q2-0-mtp | rc=0 | Vulkan0 7194.03 MiB | 35.03 -> 35.09 | 54.56 -> 53.62 | 148.4 -> 148.1 | +0.2 | gate passed |
