# Probe harnesses (kept because the docs reference them)

Scripts that produced the measurements behind `docs/PLAN.md` (D77, R5, D78/B3, D81, D82) and
`docs/unreviewed-areas.md` §35, §42. They were written in `tmp/` (gitignored) and would have rotted there.

| script | what it does | evidence it produced |
| --- | --- | --- |
| `p33-coldbox.py` | starts a spare-port gateway, **captures the production argv** it spawns, then benches that argv with/without `--spec-type` | `archive/evidence/p33.csv` (`coldbox-*`, `cpumoe-*`, `flash-rocm-*`) |
| `r5-kolibri.py` | kolibri (SWA) blob size with and without `--ctx-checkpoints` | `archive/evidence/r5-kolibri.txt` |
| `p63-clean.py` | drops an SD SSE body mid-render, then chats, and reports whether the renderer survived | `archive/evidence/p63-collide-clean.txt`, §35.1 |
| `b3-verify.py` | the B3 acceptance probe: 1-second sampling for "sd-cli and llama-server alive together" | `archive/evidence/b3-verify.txt` |
| `p5-0-job.sh` (+ `p5-0-ts.env`) | the **bounded dispatched job** pattern: `trap` teardown, hard `timeout`, prints `CLEAN` only after a post-call sweep | the P5.0 server-start probe (133 s end to end) |
| `kvprobe-p5-0.py` | the **P5.0 driver** the job script launches: does a save/restore survive `save p0 (A) → stop A → start B → … → start A → restore p0__<keyA>`? Real conversation turns fed back, because canned fixtures diverge on turn 1 | `docs/unreviewed-areas.md` §19c, `logs/kvprobe-p5-0*.jsonl` |
| `gateway-load-probe.sh` | **the generic load probe** — one profile through the real gateway on spare ports: `MemAvailable` before/after (that is how `memory-gib` is set), per-request wall + `usage` + `timings`, the backend load lines (`Vulkan0` vs `CPU_Mapped`, `offloaded N/N`, KV cell sizes, warnings), teardown, `CLEAN`. Env: `PROFILE`, `DEPTH` or `PAYLOAD`, `MAX_TOKENS`, `RUN_TAG`, `TIMEOUT` | `docs/unreviewed-areas.md` §42, §42.1 (inkling 26.70 / 30.10 GiB live desktop) |
| `bench-build.sh <llama-bench> <model> <load-mode> <tag>` | one `llama-bench` arm with the profile's own flags (`-ngl -fa -b -ub -ctk -ctv -t -d -r`), device capability line captured from stderr, timeout + exact-name teardown | the Vulkan-vs-ROCm table in `docs/model-onboarding.md` §4 |
| `mkpayload.py --model --out --depth [--image]` | writes **and validates** a chat body of a chosen prompt size (`--image` adds an inline base64 part for a vision check). Never inline a big body in a shell `-d`: it truncates and the gateway answers "trailing characters" | the 11 573-token prompt behind §42.1 |

All of them are **destructive by design** (they start and stop real backends on spare ports
18443/11999/11998/11443 and never the default 11440/11441 — `AGENTS.md` §1 rule A) and each tears down
what it started. Read the header of a script before running it; the memory ladder in `AGENTS.md` §1
applies (they load real models). The order to use them in — header check, load probe, bench, backend
comparison — is [`docs/model-onboarding.md`](../../docs/model-onboarding.md).

They moved here from `tmp/` on 2026-11-20; the paths in the docs were updated in the same commit, and
`gateway-load-probe.sh` / `bench-build.sh` / `mkpayload.py` joined them on 2026-11-24 for the same
reason: D81/D82 cite their numbers.

The driver `kvprobe-p5-0.py` is launched by `p5-0-job.sh` (line ~90), so the pair stays together; the
references in `docs/unreviewed-areas.md` were updated in the same commit. Moved out of the repo root on
2026-11-20 (it was the last untracked file).
