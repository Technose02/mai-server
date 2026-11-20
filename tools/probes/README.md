# Probe harnesses (kept because the docs reference them)

Four scripts that produced the measurements behind `docs/PLAN.md` (D77, R5, D78/B3) and
`docs/unreviewed-areas.md` §35. They were written in `tmp/` (gitignored) and would have rotted there.

| script | what it does | evidence it produced |
| --- | --- | --- |
| `p33-coldbox.py` | starts a spare-port gateway, **captures the production argv** it spawns, then benches that argv with/without `--spec-type` | `archive/evidence/p33.csv` (`coldbox-*`, `cpumoe-*`, `flash-rocm-*`) |
| `r5-kolibri.py` | kolibri (SWA) blob size with and without `--ctx-checkpoints` | `archive/evidence/r5-kolibri.txt` |
| `p63-clean.py` | drops an SD SSE body mid-render, then chats, and reports whether the renderer survived | `archive/evidence/p63-collide-clean.txt`, §35.1 |
| `b3-verify.py` | the B3 acceptance probe: 1-second sampling for "sd-cli and llama-server alive together" | `archive/evidence/b3-verify.txt` |
| `p5-0-job.sh` (+ `p5-0-ts.env`) | the **bounded dispatched job** pattern: `trap` teardown, hard `timeout`, prints `CLEAN` only after a post-call sweep | the P5.0 server-start probe (133 s end to end) |
| `kvprobe-p5-0.py` | the **P5.0 driver** the job script launches: does a save/restore survive `save p0 (A) → stop A → start B → … → start A → restore p0__<keyA>`? Real conversation turns fed back, because canned fixtures diverge on turn 1 | `docs/unreviewed-areas.md` §19c, `logs/kvprobe-p5-0*.jsonl` |

All four are **destructive by design** (they start and stop real backends on spare ports 18443/11999/11998/11443)
and each tears down what it started. Read the header of a script before running it; the memory ladder in
`AGENTS.md` §1 applies (they load real models).

They moved here from `tmp/` on 2026-11-20; the paths in the docs were updated in the same commit.

The driver `kvprobe-p5-0.py` is launched by `p5-0-job.sh` (line ~90), so the pair stays together; the
references in `docs/unreviewed-areas.md` were updated in the same commit. Moved out of the repo root on
2026-11-20 (it was the last untracked file).
