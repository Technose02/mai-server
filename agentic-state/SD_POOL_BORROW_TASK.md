# SD_POOL_BORROW_TASK — P6: stable diffusion borrows the pool (save → stop → render → lazy restore)

Status: **P6.1 landed 2026-11-14 as B1** (operator: D70, 2026-11-16 — B1 confirmed, with the B3 escape
hatch written down in §6b *before* it is needed). Q3 is answered: the borrow's guard travels into the
response body.
Evidence: `docs/unreviewed-areas.md` §29 (read from source, not run) + KV-LOSS-FINDINGS **C3**
(2026-10-29: "keep it … KV saving on that stop path is a 3.2ff concern, knowingly deferred" — it never
got picked up). Precondition measured by **P5.0** (§28): a blob saved before a stop restores into a
reloaded process and the next prompt re-prefilled 24 of 710 tokens.

## 1. The bug today

`POST /api/sd/{sd_config}` (`application/stablediffusionrouter.rs`) stops the LLM on `Running`,
`Starting` and `Stopping`, binds the old config to `_previously_running_model`, and drops it. No
`save_kv`, no manifest, no log: the chat's context is destroyed **unsaved**, the dirty flag stays set
with no blob behind it, and the next turn pays a reload with nothing to restore. It also leaves the
**embeddings** `llama-server` resident, so "SD gets all resources" is two thirds true, and the whole
borrow happens **outside the D40 activation lock** — so `current_profile`/`last_known_cfg` claim a slot
that is gone, and a chat request arriving mid-render would start loading a model **next to** a running
`sd-cli` (measured: `sd-cli` + krea-2 is already fatal at 17 GiB available with no LLM resident).

## 2. The decision (D51)

1. **Lazy restore (variant B).** Save before the stop; restore nothing when the job ends. The next chat
   request resolves the chat model and the §9 case table reloads + restores the blob. Chosen over eager
   because eager (a) cannot hook where the old code sits — `process_prompt` returns while the job is still
   streaming through the response body (§29b) — (b) would not fire at all if the client drops the SSE body,
   (c) has to wait for the `sd-cli` child to *exit*, not for `GenerationFinished`, and (d) pays a full load
   even when the user is done rendering.
2. **The borrow holds the D40 activation lock** end to end: save → stop → render → release. A chat request
   mid-render **waits** instead of loading a second resident model. That is the point, not a cost.
3. **Stop both backends** (LLM + embeddings) — completes C3's "SD must get all resources" (operator,
   2026-10-29) and matches D48's "all `llama-server` processes".
4. **Chat path stays.** See the evaluation below.
5. **Clear the KV claims on the stop** (`current_profile = None`, `last_known_cfg = None`) as D48 does, and
   log the save, the stop and what a later request will restore.
6. **`/stop` (D48) aborts the render** (`abort_all()` — verified to *kill and await* the child, U4/§27d) but
   **never discards a KV context**: the save rules are unchanged.
7. **`min_tokens` still gates the save.** Under it, nothing is written — and nothing is won: a context
   shorter than the gate is cheaper to re-prefill than to write and read back (operator, 2026-11-11).

## 3. Question 4, evaluated — chat path vs a "special" SD route class

| | **chat path (chosen)** `/api/sd/{config}` on the bare host | a new KV-free SD class (e.g. `/sd/…`) |
| --- | --- | --- |
| correctness | the save belongs to the **evicted profile**, not to the route: SD has no KV identity of its own, it borrows the pool from whoever holds it | "no saving/restoring" means the eviction is unsaved — **that is today's bug**, re-created by design |
| code | one borrow site, reuses `save_kv`/`save_current_before_stop`, `Profile` untouched | a third route class in D43's table + its own auth + the *same* lock and the *same* save of `current_profile`, i.e. more code doing the same thing |
| contract | SD is a human action on the human route, next to `/chat` and `/model`; machines keep to `/slot-n/…` | makes the route table claim a conversation where there is none (SD has no model, no alias, no KV) |
| persistence | `p0`'s blob is the thing protected — which is what the user wants back | protects nothing; would need an exception rule "this route evicts but never persists" |

**Winner: the chat path** — and the reason is the first row: a route cannot own a KV context it does not
have, so the "special" class buys a third category and re-opens the data loss.

## 4. Steps (one per commit, `P6 step N:`, docs in the same commit, gates = `AGENTS.md` §4)

* **P6.1 — stop the loss — LANDED 2026-11-14** (`borrow_pool_for_render`, `PoolBorrow` into the body, five tests). In the SD route: take the activation lock, `save_kv(current_profile,
  last_known_cfg)` before the stop, stop **both** backends, clear the KV claims, log it. Independent of
  P5.2: an SD request already names no model, so the lazy half works with today's resolution too.
  Tests (mock controller + stub slot server): a dirty `p0` is saved before the SD stop; a clean slot is
  not; below `min_tokens` the save is skipped and the stop still happens; embeddings are stopped too; the
  KV claims are `None` afterwards; a concurrent chat request waits on the lock (no second spawn).
* **P6.2 — the honest restart — LANDED 2026-11-14** (`kv-restore: restored 4487 tokens`, 517 re-prefilled; two renders serialized). Prove the lazy half live: chat → `/api/sd` render → chat again answers on
  the same conversation with a small `prompt eval time` (§28's method), and `/stop` mid-render leaves the
  blob and idles everything.
* **P6.3 — the runner questions — OPEN** (`unreviewed-areas.md` §35) (§29e): does a dropped SSE body kill the child? what does a second
  request on the same `sd_config` do? how long does the pool take to come back? Answers into §29; they
  decide whether eager restore is ever worth adding.

## 5. Rules that bite

* **A probe is a bounded dispatched job** (`AGENTS.md` §1 D): one tool call, own trap, ≤5 min, returns only
  after `CLEAN`. Reuse `tools/probes/p5-0-job.sh`.
* Spare backend ports **11999/11998**, never 11440/11441; same llama.cpp build as what is serving (re-read
  it: `b12242-3b4d6ab3f` on 2026-11-11, the docs said `b12098-149f5641b`).
* No wall-clock timeouts inside the gateway (D20); caps belong to the harness.
* Never `git add -A` (the operator's config JSONs, `docs/preview-v2/`,
  `docs/kv-persistence-and-agents.md`). `cargo fmt --all` **is** a gate since 2026-11-16 (pinned
  toolchain), and the accidental `package-lock.json` / `prompt-injection-smell-2026/` are gone
  (deleted 2026-11-20).

## 6. Operator questions

* **Q1 (P5.1, the dead SD block) — WITHDRAWN 2026-11-11.** `stablediffusionrouter.rs:79-93` is not dead
  weight, it is this decision in the wrong place: it stays until P6 replaces it with the real hook, and its
  comment gets rewritten to say *why* (the job outlives the handler).
* **Q2 (P5.5, still open):** may the plan edit `gw-server/http/curl.sh`, the operator's script that points
  at the admin API D47 withdraws?

* **Q3 (P6.1, ASKED 2026-11-12, UNANSWERED — it gates the step).** How far does the borrow's D40 guard
  reach? The hazard (§29d) is a chat request arriving *mid-render* and loading a model next to a live
  `sd-cli`, but `process_prompt` returns `Sse::new(stream).into_response()` and the `sd-cli` child is
  driven by the response **body** (§29b), so a guard taken in the handler is released long before the
  render ends. Three shapes, none free:
  * **B1** — `activation_lock.lock_owned()`, move the `OwnedMutexGuard` into the SD stream (touches
    `defaultstablediffusionservice.rs`: the `break` arms and the drop path). Correct while a client
    watches the stream; releases early if the client drops the body, which §29e says may leave the
    child running.
  * **B2** — the guard covers save → stop both → clear the claims only, inside one new models-port
    method. Cheapest and honest; the mid-render hole stays open and is P6.2/6.3's after §29e is
    measured. Its test is "a chat request waits **during the stop**", not "during the render".
  * **B3** — a holder that keeps the guard until the job reports idle. Needs a job-idle signal the
    gateway does not obviously have: `StableDiffusionServiceInPort` exposes only `process_prompt`,
    `abort_all`, `list_apis`, and the child lives behind `StableDiffusionConfigRunnerOutPort` in the
    adapter, so B3 means widening that port first.
  The §4 test list ("a concurrent chat request waits on the lock, no second spawn") passes only with
  B1 or B3. **Re-read the code before choosing any of this** — the above was read from source on
  2026-11-12, never run.
  **ANSWERED 2026-11-16 (operator, D70): B1 — and B3 stays documented as the escape hatch below.**

### 6b. The B3 escape hatch (operator condition on D70, written before it is needed)

B1 is what P6.1 shipped: `borrow_pool_for_render()` takes `activation_lock.lock_owned()` and moves the
`PoolBorrow` into the render's **response body**. Its one known weakness is exactly the one it cannot
see: a client that **drops** the stream releases the borrow while `sd-cli` may still be running (§29e is
unmeasured). Today that is the residue documented in `docs/unreviewed-areas.md` §35.1.

Switch to B3 **if** any of these show up (any one is enough — do not wait for a device loss):

1. a render whose SSE body is dropped (tab closed, proxy timeout, `curl` interrupted) leaves an
   `sd-cli` child running while a chat request then loads a model next to it;
2. a chat request is served *while* a render is visibly still writing to its output file;
3. §35.1 gets measured and the answer is "a dropped body does not kill the child" — that alone is the
   trigger, because it turns B1's "usually" into a known hole.

**STATUS 2026-11-18: triggers 1 and 3 are both MEASURED** (docs/unreviewed-areas.md §35.1, §29e).
A dropped body left `sd-cli` rendering (185 s observed, `kill_on_drop: false`, `error sending
StableDiffusionEvent::…: channel closed`); the borrow released at the drop, the guard then admitted a
25 GiB chat model at `MemAvailable 99.7 GiB - ok`, the chat answered **200 in 17.9 s**, and **the render
died ~13 s into that load producing no output** (kernel: `amdgpu … VM memory stats for proc sd-cli(…):
is non-zero when fini`; no OOM, no `amdgpu_vm_validate`). Same-size control alone: **96 s, complete**.
So B1 is not "usually" enough here — it is a measured hole, and the three steps below are the fix.

**TAKEN 2026-11-18 — D78 (operator: "both: yes").** The three steps are implemented as written:
`StableDiffusionCppConfig::run` now returns `(Receiver, JoinHandle<()>)` (the handle resolves when the
child is gone), `StableDiffusionConfigRunnerOutPort::await_job_idle()` exists (adapter, next to the
per-job config), and `DefaultStableDiffusionService::process_prompt` moves the `PoolBorrow` into a task
that awaits it — **the response body no longer owns the borrow**. Acceptance tests live in
`defaultstablediffusionservice.rs` (dropped body keeps the pool until the child exits; an abort releases
it then, once; a job that never starts releases it with the error). Live re-measurement of the same
collision: 97 samples, **0** with `sd-cli` + `llama-server` together, the chat waited 87.9 s (the
render's remaining 82.4 s) and answered `200`, and the render completed instead of dying.

**The change, in three steps, smallest first:**

1. **Widen the port with the one signal B1 lacks** — `StableDiffusionServiceInPort` gains
   something like `async fn await_job_idle(&self)` (or `process_prompt` returns a
   `(Sse, PoolBorrow-releasing handle)`), implemented in the adapter where the child actually lives
   (`StableDiffusionConfigRunnerOutPort`), which is the only place that knows a job started and ended.
   Until the child *exits*, nothing may take the borrow.
2. **Keep the borrow alive past the body** — move the `PoolBorrow` from the response body into the
   adapter's job handle (or into a task that awaits `await_job_idle()` and drops it), so the release
   point is "the child is gone", not "the stream ended". The route body no longer owns the lock.
3. **Acceptance (write these tests first):** (a) a client that drops the body mid-render keeps the pool
   borrowed until the child exits — a chat request arriving then *waits*, and `sd-cli` is gone before
   any model loads; (b) a normal render still serializes two concurrent requests; (c) `/stop` mid-render
   aborts the child and releases the borrow once, not twice.

**What B3 does *not* fix:** the `min_tokens` save gate (§35.2), the fact that only `zimageturbo` has
been exercised (§35.3), and two gateways sharing ports (AGENTS §1 rule A). Those stay open either way.
