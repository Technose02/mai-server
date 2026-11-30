# kolibri-1.1 — served by a PR build, migrate it the day mainline carries the fix

Status 2026-11-30: **servable, tuned, in the catalogue — but fork-pinned.** `scripts/fork-check.sh`
answers "can it move to mainline yet?" each cycle; `scripts/kolibri-check.sh` gives the surrounding
evidence.

## Why it needs a fork

`/model_data/huggingface/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q8_0.gguf` is 80.0 GB (74.6 GiB) with
**two dense leading layers**. Mainline's `src/models/kolibri1.cpp:55` creates
`layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0)`
for **every** layer, so a mainline build dies in 0.15 s:

```
llama_model_load: error loading model: check_tensor_dims: tensor 'blk.0.ffn_gate_inp.weight' not found
```

PR **#32891** "model : add Kolibri-1.1 support" (repo `hirschsn/llama.cpp`, branch `sh/kolibri-1.1`,
head `5f4d222898ddb12cf581edf1b7e841d80e0b2e17`, base master `a0677c341`, 27 files, `mergeable_state: dirty`)
adds dense-FFN-prefix support through `LLM_KV_LEADING_DENSE_BLOCK_COUNT` (`hparams.n_layer_dense_lead`,
`src/models/kolibri1.cpp:25`), plus sparse attention in all full-attention layers, K/V sharing between
full-attention layers and `GGML_OP_ROUND_NVFP4` (`ggml_round_nvfp4`, CPU/CUDA/Metal — **no
ggml-vulkan changes**, which is why the Vulkan build is the plain upstream Vulkan stack).

Migration test, either form:

```bash
git -C /data0/inference/llama.cpp grep -c n_layer_dense_lead origin/master -- src/models/kolibri1.cpp
git -C /data0/inference/llama.cpp merge-base --is-ancestor 5f4d222898 origin/master && echo merged
```

## The fork build

```
git -C /data0/inference/llama.cpp fetch --no-tags https://github.com/hirschsn/llama.cpp \
    'sh/kolibri-1.1:refs/forks/hirschsn/kolibri-1.1'
scripts/fork-build.sh kolibri-1.1-q8 both      # → build-vulkan-5f4d222898, build-rocm-5f4d222898
```

Both are `b12572-5f4d22289`. The fetch creates a ref, no branch, and moves no HEAD — this is exactly the
"do not disturb anything for the other models" requirement: only profiles whose executable names these
two trees see them. The row lives in `data/forks.tsv` (marker `src/models/kolibri1.cpp:n_layer_dense_lead`).

## Backend and speed — Vulkan

`tools/probes/bench-build.sh`, `-ngl 99 -lm mlock -fa on -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -t 16 -r 1`:

| depth | backend | pp512 | tg128 |
| --- | --- | --- | --- |
| 0 | Vulkan | 984.15 | **37.28** |
| 0 | ROCm | 900.29 | 29.96 |
| 2048 | Vulkan | 1005.30 | **34.42** |
| 2048 | ROCm | 1002.39 | 28.57 |
| 8192 | Vulkan | 667.93 | 31.03 |

Prefill parity, decode +20 % on Vulkan ⇒ the profile uses `build-vulkan-5f4d222898` (consistent with D52).

**Caveat measured here:** 2 of 4 Vulkan `llama-bench` invocations that ran **several tests in one
process** (`PP=512,2048,8192`) aborted with `vk::DeviceLostError` / `vk::Queue::submit:
ErrorDeviceLost`; every single-test run succeeded and `llama-server` serving never lost the device.
Run one PP per invocation for this shape and treat a lost device in a multi-test run as the harness,
not the model. Prefill on this shape is also noisy (984 vs 658 for the same command at depth 0) —
repeat before believing a prefill delta; decode was stable at 37.3-37.8.

## The profile

`staticmodelconfig/static_config_files/kolibri-1.1-q8.json` — profile `kolibri-1.1-q8`, model
`Kolibri-1.1-Q8_0.gguf`, executable `build-vulkan-5f4d222898/bin/llama-server`, `ctx-size 262144`,
`load-mode mlock`, `memory-gib 80`, request defaults temperature 1.0 / top-k 128 / top-p 0.99,
`capabilities: ["completion"]`, `vocab-type 2`. The name must not end in `-<digits>`, `-max`, `-min`,
`-small` — the ctx window is parsed from the suffix.

Measured: `model buffer = Vulkan0 75911.77 MiB + Vulkan_Host 332.03 MiB`, `51/51 layers`,
`MemAvailable 116.05 → 36.79` (≈79.3 GiB) at ctx 262144; at ctx 131072 the buffer is **identical**
(consumption 76.7 GiB) because sparse attention and K/V sharing keep the cache cheap. Load gate: 0
errors. `gateway-check.sh kolibri-1.1-q8` → `http 200`, 64 completion / 9949 prompt tokens, guard line
"declares 80 GiB, reserve 6 GiB — ok", spawn program = the fork tree.

## The migration (do this the cycle `fork-check.sh` says MAINLINE-READY)

1. `scripts/build.sh <tip-sha10> vulkan`; `probe-load.sh kolibri-1.1-q8 --executable <tip tree>/bin/llama-server`
   (the load line must still say `Vulkan0`, 51/51 layers, and re-measure the `MemAvailable` delta —
   `memory-gib` is what a start consumes and the PR's merge can change it).
2. `ab.sh kolibri-1.1-q8 --old build-vulkan-5f4d222898/bin/llama-server --new <tip tree>/bin/llama-server --gate`
   — decode parity or better, or say plainly that the fork build is faster and ask before migrating.
3. `adopt.sh --profiles kolibri-1.1-q8 --new-vulkan <tip tree>` (no rebuild of gw-server needed).
4. `builds-audit.sh --archive` — the fork trees become ARCHIVE-CANDIDATE the moment nothing points at
   them (moved to `llama.cpp-archive/`, never deleted); then delete the row from `data/forks.tsv`.
5. Keep the old fork tree for one cycle as the rollback target, then let the audit archive it.
6. Gate: `cargo fmt --all --check`, `cargo test --release --workspace -- --test-threads=1`.
7. Report the migration as a plain item: "kolibri-1.1 moved off PR #32891 onto mainline build b<…>".