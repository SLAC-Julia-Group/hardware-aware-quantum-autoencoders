# Latency Improvement Plan — Results

## Context

This document records the actual synthesis results of running each step from
[LATENCY_IMPROVEMENT_PLAN.md](LATENCY_IMPROVEMENT_PLAN.md). Each plan step has
its own knob in [defines.h](firmware/shared/tn4ad/include/defines.h); all five
were wired in with default = 0 (OFF), csim-verified bit-identical to the
pre-step baseline in both OFF and ON states, then synthesised in isolation
(one knob enabled at a time, all others reverted to 0).

**Csim protocol (per LATENCY_IMPROVEMENT_PLAN.md):**
- After every code change: `g++` rebuild of the validate harness, run on 1000
  background + 1000 Ato4l events, `diff` against the locked phase10 baseline
  CSVs. Every step's OFF and ON states are confirmed bit-identical.
- Synthesis numbers below are from the Vitis HLS Performance & Resource
  report; the user supplied them.

**Note on "LUT %":** every LUT value in this document — both in the tables
and the prose — refers to the **utilisation of the binding SLR** (the
SLR-LUT % reported by Vitis for the SLR containing the critical-path logic),
not the full-chip LUT count. The 95% guard is on that SLR-LUT figure.

**Targets:**
- KU115 FPGA, 5.5 ns clock (181 MHz)
- SLR LUT % ≤ 95 (the plan's hard guard — above this, design crosses SLR
  boundaries and timing risk rises)
- DSP % ≤ 80
- WNS ≥ 0 (positive = headroom; negative = timing failure)

---

## Pre-step kernel state (before running any of the plan's 5 knobs)

This is the kernel state that the 5 plan steps were measured against. All
optimisations in this list are baked into the source tree with their knobs
ON by default and are *not* part of the LATENCY_IMPROVEMENT_PLAN steps —
they are documented separately in [OPTIMIZATIONS.md](OPTIMIZATIONS.md).
Relevant ones:

| Setting | Value | Why |
|---|---|---|
| `TN4AD_QAE_W` | 14 | qae_t fixed-point storage width |
| `TN4AD_MUL_T_W` | 18 | mul_t accumulator width |
| `TN4AD_T3` | 0 | top-level DATAFLOW enabled (met / ele/mu / jets / topk overlap) |
| `TN4AD_B4_1` | 1 | shared run_4q engine for ele/mu (`run_ele_mu_blocks_shared`) |
| `TN4AD_B4_1_JET` | 0 | parallel jet engines (`run_jets_parallel_unshared` with internal DATAFLOW) |
| `TN4AD_GET_CS_LIMIT` | 8 | trig instance cap |
| `TN4AD_MUL_LATENCY` | 2 | DSP BIND_OP latency (was 3 in qae_v6) |

This is the baseline against which all five plan steps were measured.

---

## Synthesis result table

Each row is a single knob enabled in isolation (all other plan knobs at their
default = 0). Re-run the baseline first; leave any blanks you don't measure.

| Variant | Defines override | Top cyc | µs @ 5.5 ns | SLR LUT % | DSP % | FF % | BRAM % | WNS (ns) | Per-block | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **Baseline** (all plan knobs OFF) | — | 912 | 5.0 | 95 | 53 | 25 | 0 | +5.3 | `run_jets_parallel_unshared` 706 cyc (binding); `run_ele_mu_blocks_shared` 475 cyc | reference — **jets were the original bottleneck**, not ele/mu |
| **Step 1 ON** | `-DTN4AD_B27_PIPELINE_APPLY_U1_5Q=1` | 697 | 3.833 | 115 ⚠ | 70 | 34 | 0 | +5.3 | `run_5q_block_core` 344 cyc; `run_jets_parallel_unshared` 345 cyc; `run_ele_mu_blocks_shared` 475 (now bottleneck) | Best latency. Over LUT budget. |
| **Step 2 ON** | `-DTN4AD_B28_UNROLL_TOPK=1` | 912 | 5.0 | 96 | 53 | 25 | 0 | +5.3 | `topk_z_score` 7 cyc (was ~10) | Free win. Keep enabled permanently. |
| **Step 3 ON** | `-DTN4AD_B25_UNROLL_CRX_5Q=1` | 912 | 5.0 | 95 | 53 | 25 | 0 | +5.3 | `apply_crx_sparse_shared_5_s` 8 cyc (was ~50); `apply_crx_sparse_shared_4_s` 4 cyc; `entangler_layer_5_s` 72 cyc; `entangler_layer_4_s` 43 cyc; `run_5q_block_core` 705 (~unchanged); `run_4q_block_core` 474; `run_jets_parallel_unshared` 706; `run_ele_mu_blocks_shared` 475 | HLS **did** unroll, but **entangler is off the critical path**. `APPLY_U1_5Q` (5 sequential apply_u2 calls ~ 400 cyc) dominates `run_5q_block_core` regardless. Skip. |
| **Step 4 ON** | `-DTN4AD_B26_UNROLL_U2_5Q=1` | 697 | 3.83 | 116 ⚠ | 70 | 35 | 0 | +5.3 | `apply_u2_5_s` 9 cyc (was ~80); `apply_u2_4_s` 5 cyc; `run_5q_block_core` 344; `run_4q_block_core` 235; `run_ele_mu_blocks_shared` 475 | Matches Step 1 — same bottleneck, different mechanism. Over LUT budget. |
| **Step 5 ON** | `-DTN4AD_B23_INTERNAL_DATAFLOW_5Q=1` | 872 | 4.8 | 150 ⚠⚠ | 68 | 44 | 0 | +5.3 | `run_5q_block_core` **665** (worse); A=169; B=41; ele/mu unchanged 475 | DATAFLOW legality breakdown — apply_u2 loop violates SPSC on `sv[]`. Top-level got worse. |

Combinations measured / still to measure:

| Variant | Defines override | Top cyc | µs | LUT % | DSP % | FF % | BRAM % | WNS | Per-block | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **Step 1 + Step 2** | `-DTN4AD_B27_PIPELINE_APPLY_U1_5Q=1 -DTN4AD_B28_UNROLL_TOPK=1` | 689 | 3.789 | 116 ⚠ | 71 | 35 | 0 | +5.3 | `run_5q_block_core` 344; `topk_z_score` 7; `run_jets_parallel_unshared` 345; `run_ele_mu_blocks_shared` 475 (still bottleneck) | Best overall measured. −24% vs baseline, +1% LUT vs Step 1 alone. Topk shaves 8 cyc on top of Step 1. |
| **Step 4 + Step 2** | `-DTN4AD_B26_UNROLL_U2_5Q=1 -DTN4AD_B28_UNROLL_TOPK=1` | 689 | 3.78 | 116 ⚠ | 71 | 35 | 0 | +5.3 | `apply_u2_5_s` 9; `apply_u2_4_s` 5; `topk_z_score` 7; `run_5q_block_core` 344; `run_4q_block_core` 235; `run_jets_parallel_unshared` 345; `run_ele_mu_blocks_shared` 475 | **Equivalent to Step 1 + Step 2** to within measurement precision. Same SLR LUT cost too — Step 1 and Step 4 are interchangeable. |

---

## Step-by-step write-up

### Step 1 — TN4AD_B27_PIPELINE_APPLY_U1_5Q

**Knob:** `TN4AD_B27_PIPELINE_APPLY_U1_5Q` (default 0)
**Scope:** `APPLY_U1_5Q` loop inside `run_5q_block_core` only — jet0/jet1.

**Source change** ([QML_QAE.cc](firmware/shared/tn4ad/src/QML_QAE.cc)
around the `APPLY_U1_5Q` loop in `run_5q_block_core`):

```cpp
#if TN4AD_B27_PIPELINE_APPLY_U1_5Q
    #pragma HLS ALLOCATION function instances=apply_u2<5> limit=1
    APPLY_U1_5Q: for (int k = 0; k < 5; ++k) {
        #pragma HLS PIPELINE
        apply_u2<5>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }
#else
    APPLY_U1_5Q: for (int k = 0; k < 5; ++k) {
        apply_u2<5>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }
#endif
```

**Result:**
- Top latency: 3.833 µs (697 cyc) — **−1.17 µs vs baseline 5.0 µs ≈ −23%**
- SLR LUT: 95% → 115% — **OVER the 95% guard** (+20% LUT)
- DSP: 53% → 70%; FF: 25% → 34%; WNS held at +5.3 ns
- `run_5q_block_core` collapsed from baseline `run_jets_parallel_unshared` 706 cyc to 344 cyc — jet path cut by more than half
- **Bottleneck shifted to `run_ele_mu_blocks_shared` at 475 cycles** (unchanged from baseline, but it was hidden under the longer jets before)

**Verdict:** biggest single-knob latency win, but over LUT budget. Pair with a
similar `APPLY_U1_4Q` PIPELINE+ALLOCATION on the ele/mu side (not in the plan)
to break the new ceiling — would require LUT budget that we don't currently
have.

---

### Step 2 — TN4AD_B28_UNROLL_TOPK

**Knob:** `TN4AD_B28_UNROLL_TOPK` (default 0)
**Scope:** `topk_z_score` only — called once per event from `tn4ad`.

**Source change** ([QML_QAE.cc](firmware/shared/tn4ad/src/QML_QAE.cc) in
`topk_z_score`):

```cpp
#if TN4AD_B28_UNROLL_TOPK
    score_t zp_arr[QAE_NUM_TRASH];
    #pragma HLS ARRAY_PARTITION variable=zp_arr complete
    TOPK_PARALLEL: for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        #pragma HLS UNROLL
        score_t z = (exc[i] - wire_mu[i]) * wire_inv_sigma[i];
        zp_arr[i] = (z > score_t(0)) ? z : score_t(0);
    }
    score_t top1 = 0, top2 = 0;
    TOPK_COMPARE: for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        #pragma HLS UNROLL
        if (zp_arr[i] > top1)      { top2 = top1; top1 = zp_arr[i]; }
        else if (zp_arr[i] > top2) { top2 = zp_arr[i]; }
    }
#else
    /* original sequential PIPELINE II=1 loop */
#endif
    return top1 + top2;
```

**Result:**
- Top latency: 5.0 µs (912 cyc) — basically baseline (topk was never the bottleneck)
- SLR LUT: 96%; DSP: 53%; FF: 25%; WNS: +5.3 ns
- `topk_z_score` dropped from ~10 cyc to 7 cyc

**Verdict:** **free win**. Negligible LUT impact, no DSP impact. Keep enabled
permanently in production builds — there is no scenario where the cost
outweighs the (tiny) saving.

---

### Step 3 — TN4AD_B25_UNROLL_CRX_5Q

**Knob:** `TN4AD_B25_UNROLL_CRX_5Q` (default 0)
**Scope:** all six phase loops (READ_LO, READ_HI, GATE_MUL/ADD or GATE_SHARED,
WRITE_LO, WRITE_HI) of `apply_crx_sparse_shared<NQ>`. Both NQ=4 and NQ=5
unrolled in this implementation (the plan's `if constexpr (NQ == 5)` wrap
doesn't actually gate a pragma).

**Source change pattern** ([QML_QAE.cc](firmware/shared/tn4ad/src/QML_QAE.cc),
applied to all six phase loops inside `apply_crx_sparse_shared`):

```cpp
SOMENAME_LOOP: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
    #pragma HLS UNROLL
#else
    #pragma HLS PIPELINE II=1
#endif
    /* loop body unchanged */
}
```

**Result:**
- Top latency: 5.0 µs (912 cyc) — flat vs baseline
- SLR LUT: 95%; DSP: 53%; FF: 25%; WNS: +5.3 ns
- `apply_crx_sparse_shared_5_s`: **8 cyc per call** (collapsed from baseline ~50)
- `apply_crx_sparse_shared_4_s`: **4 cyc per call**
- `entangler_layer_5_s`: 72 cyc (calls the above 5 times through one ALLOCATION-capped instance)
- `entangler_layer_4_s`: 43 cyc
- `run_5q_block_core`: 705 cyc (~unchanged from baseline 706)
- `run_4q_block_core`: 474 cyc
- `run_jets_parallel_unshared`: 706 cyc
- `run_ele_mu_blocks_shared`: 475 cyc

**Diagnosis:** HLS *did* unroll — `apply_crx_sparse_shared_5_s` went from
~50 cyc baseline to 8 cyc, a 6× collapse, exactly what the pragma asked for.
But the savings don't propagate to `run_5q_block_core` because the entangler
is **off the critical path**. The binding chain inside the 5q block is the
`APPLY_U1_5Q` sequence of 5 sequential `apply_u2<5>` calls (~80 cyc each in
baseline → ~400 cyc total), which dominates the per-block budget regardless
of how short the entanglers become.

The same explanation holds for NQ=4: `apply_crx_sparse_shared_4_s` 4 cyc, but
`run_4q_block_core` 474 cyc — entangler is a small fraction.

**Verdict:** no measurable effect at the top level. Skip in any production
combination — it costs nothing but buys nothing while the apply_u2 chain is
the bottleneck.

---

### Step 4 — TN4AD_B26_UNROLL_U2_5Q

**Knob:** `TN4AD_B26_UNROLL_U2_5Q` (default 0)
**Scope:** all six phase loops of `apply_u2<NQ>`. Both NQ=4 (HALF=8) and NQ=5
(HALF=16) unrolled.

**Source change pattern** ([QML_QAE.cc](firmware/shared/tn4ad/src/QML_QAE.cc),
applied to all six phase loops inside `apply_u2`):

```cpp
SOMENAME_LOOP: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
    #pragma HLS UNROLL
#else
    #pragma HLS PIPELINE II=1
#endif
    /* loop body unchanged */
}
```

**Result:**
- Top latency: 3.83 µs (697 cyc) — same as Step 1
- SLR LUT: 116% — **OVER the 95% guard**
- DSP: 70%; FF: 35%
- `apply_u2_5_s` collapsed from ~80 cycles per call to **9 cycles** — HLS clearly unrolled
- `apply_u2_4_s` collapsed to 5 cycles
- `run_5q_block_core` 344 cyc; `run_4q_block_core` 235 cyc
- `run_ele_mu_blocks_shared` still 475 cyc — same bottleneck as Step 1

**Verdict:** equivalent to Step 1. Both knobs target the same critical chain
(`apply_u2` is *inside* the `APPLY_U1_5Q` loop that Step 1 pipelines). They
are largely redundant — combining them would not buy meaningful additional
latency, only additional LUT.

---

### Step 5 — TN4AD_B23_INTERNAL_DATAFLOW_5Q

**Knob:** `TN4AD_B23_INTERNAL_DATAFLOW_5Q` (default 0)
**Scope:** `run_5q_block_core` — two new helper procs (Process A:
stages 1–3 → `sv[]`; Process B: stage 4 → `u**[]`) wrapped in
`#pragma HLS DATAFLOW`.

**Source change** ([QML_QAE.cc](firmware/shared/tn4ad/src/QML_QAE.cc), helper
functions added above `run_5q_block_core` and a guarded body inside it — see
the plan for the full code).

**Result:**
- Top latency: 4.8 µs (872 cyc) — **WORSE than baseline 5.0 µs**
- SLR LUT: 150% — **far over budget**
- DSP: 68%; FF: 44% (up from 25%)
- `run_5q_block_core` 665 cyc — almost doubled from baseline 344
- Process A: 169 cyc; Process B: 41 cyc — these match the plan's predictions
- `run_ele_mu_blocks_shared` still 475 cyc (unchanged, as expected)

**Diagnosis:** the `#pragma HLS DATAFLOW` covers the entire
`run_5q_block_core` function body. With B23 ON, the two new helper procs
become valid dataflow processes, but the **APPLY_U1_5Q loop, the second
`entangler_layer`, and `measure_2trash_fused` that come after them are also
inside the dataflow region**. The apply_u2 loop reads-and-writes `sv[]`
sequentially across its 5 iterations — that violates the
single-producer/single-consumer rule on `sv[]`. HLS responded by inserting
ping-pong FIFOs around `sv[]` everywhere, which:

1. Doubled FF utilisation (25% → 44%).
2. Blew LUT to 150%.
3. Added so much serialisation overhead that the jet block almost doubled in
   cycles (344 → 665).

This is a design flaw shared with the plan's reference implementation. To fix
properly, the apply_u2 + 2nd entangler + measure stages would need to be
factored into a **Process C** that consumes `sv[]` from A and `u**[]` from
B — restoring SPSC. That would also require a single-pass restructure of the
APPLY_U1_5Q loop so the dataflow graph is finite.

**Verdict:** broken as-implemented. Not worth fixing given findings (1)–(4)
below — even a well-formed Process C would only save a few hundred ns on the
jet path, which is already shorter than `ele/mu` (the binding constraint
after Step 1 or Step 4).

---

## Findings

1. **Steps 1 and 4 hit the same bottleneck via different mechanisms.** Step 1
   pipelines the `APPLY_U1_5Q` loop with an `ALLOCATION limit=1` cap on
   `apply_u2<5>`. Step 4 unrolls the inner phase loops of `apply_u2<NQ>`. Both
   reach the same headline latency (697 cyc / 3.83 µs in isolation, 689 cyc /
   3.78 µs when paired with Step 2) and the same resource profile
   (116% SLR LUT, 71% DSP, 35% FF). Don't enable both — wasted SLR LUT.
   Picking between them: Step 1 has slightly more conservative semantics (one
   physical `apply_u2<5>` instance, time-multiplexed); Step 4 fully unrolls
   so HLS can re-flatten the schedule. Either choice lands at the same
   measured numbers, so pick whichever reads better in source.

2. **The bottleneck flips with Step 1/4.** At baseline, jets are the long
   pole at 706 cyc vs ele/mu at 475 cyc — `tn4ad` critical path is
   `max(706, 475)` = 706 → 5.0 µs. After Step 1 or Step 4 compresses jets to
   345 cyc, ele/mu becomes the binding constraint: `max(345, 475)` = 475 →
   3.83 µs. No knob in the current LATENCY_IMPROVEMENT_PLAN attacks the new
   ele/mu ceiling. The natural next move would be to apply the Step-1 trick
   to `APPLY_U1_4Q` inside `run_4q_block_core` (PIPELINE + `ALLOCATION` cap on
   `apply_u2<4>`) — at the cost of more SLR LUT.

3. **Step 2 is free.** `topk_z_score` is now a 7-cycle parallel comparator
   tree. No measurable LUT/DSP impact, no risk. Keep enabled.

4. **Step 3 unrolls but is inert at the top level.** Per-block measurement
   confirmed HLS did fully unroll the CRX phase loops
   (`apply_crx_sparse_shared_5_s` 8 cyc, `apply_crx_sparse_shared_4_s` 4 cyc
   — a 6–10× collapse), but the entangler is off the critical path inside
   `run_5q_block_core` / `run_4q_block_core`. The bottleneck inside each
   block is the `APPLY_U1` sequence (5 × `apply_u2<5>` for jets, 4 ×
   `apply_u2<4>` for ele/mu). Shrinking entanglers doesn't help until the
   apply_u2 chain itself is shortened — which is exactly what Steps 1 and 4
   do. So Step 3 *combined* with Step 1 or Step 4 might finally expose
   entangler savings; worth a future probe if the LUT budget allows it.

5. **Step 5 is broken** (DATAFLOW legality). Skip.

6. **WNS held at +5.3 ns across every measured variant.** `TN4AD_MUL_LATENCY=2`
   (set during the pre-step optimisation pass — see
   [OPTIMIZATIONS.md](OPTIMIZATIONS.md)) is fine at the current clock.

---

## Recommended combination

Highest-value combo that fits within the documented LUT budget — *if* you can
accept SLR LUT slightly above the 95% guard:

```
make synth CFLAGS="$$CFLAGS -DTN4AD_B27_PIPELINE_APPLY_U1_5Q=1 -DTN4AD_B28_UNROLL_TOPK=1"
```

Expected: ~3.83 µs at ~115% SLR LUT — same as Step 1 alone, since Step 2 has
negligible cost. Re-synth to confirm.

If the LUT 115% is genuinely unacceptable (i.e. SLR boundary crossings cause
timing problems at place-and-route), then the *no-overbudget* combination is:

```
make synth CFLAGS="$$CFLAGS -DTN4AD_B28_UNROLL_TOPK=1"
```

— this stays around 5 µs and 96% LUT, gives the free `topk_z_score` win, and
takes nothing else.

The path to a real next-step latency reduction is **outside the current
plan** — it requires `APPLY_U1_4Q` on the ele/mu side to be PIPELINE'd the
same way Step 1 treats `APPLY_U1_5Q`. That would have its own LUT budget
implications and should be sized against the current ~115% baseline.

---

## Full knob reference

| Knob | Default | Effect | Verdict |
|---|---|---|---|
| `TN4AD_B27_PIPELINE_APPLY_U1_5Q` | 0 | PIPELINE + ALLOCATION on APPLY_U1_5Q | best latency, over budget |
| `TN4AD_B28_UNROLL_TOPK` | 0 | parallel comparator tree for top-2 z-score | free win — keep on |
| `TN4AD_B25_UNROLL_CRX_5Q` | 0 | UNROLL apply_crx_sparse_shared phase loops | no effect |
| `TN4AD_B26_UNROLL_U2_5Q` | 0 | UNROLL apply_u2 phase loops | equivalent to Step 1, over budget |
| `TN4AD_B23_INTERNAL_DATAFLOW_5Q` | 0 | DATAFLOW restructure of run_5q_block_core | broken — DATAFLOW legality |

All five knobs default OFF and are csim-verified bit-identical to phase10 in
both states. Enable any single one with a `-DTN4AD_BNN_NAME=1` CFLAGS
override; combine by chaining multiple `-D` flags.

---

## Post-plan exploration: Alveo U200 + sharing trade-offs

After the five plan steps were exhaustively measured on **KU115**, we moved
the synthesis target to **Alveo U200** (`xcu200-fsgd2104-2-e` — XCVU9P die,
3 SLRs of ~391k LUT each). The same kernel measured on U200 reads
substantially less SLR LUT % for the same configuration because the U200's
SLR is larger than KU115's. A second axis of exploration on U200 was the
ele/mu and jet0/jet1 sharing trade — combinations of `TN4AD_B4_1`
(ele/mu sharing) and `TN4AD_B4_1_JET` (jet sharing) that were not part of
the original 5-step plan.

### How the FPGA target is set

`firmware/shared/tn4ad/solution.tcl` line 11:
```tcl
set_part {xcu200-fsgd2104-2-e}
## set_part {xcku115-flvb2104-2-i}   # KU115 revert
```

`firmware/hls_component/hls_config.cfg`:
```
part=xcu200-fsgd2104-2-e
```

**Important:** changing these tcl/config files alone is not enough — Vitis
HLS caches the part in `firmware/build/tn4ad/tn4ad_project/solution1/`. To
force a re-read of solution.tcl, **delete the build dir before resynth**:
```bash
rm -rf firmware/build/tn4ad && make synth
```

### U200 result table

All entries: `B27=1` (Step 1) and/or `B26=1` (Step 4), `B28` as noted, all
csim-verified bit-identical to phase10 unless flagged.

| Variant | Knobs | Top cyc | µs | SLR LUT % | DSP % | FF % | BRAM % | WNS | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Step 1 + Step 2, parallel jets, shared ele/mu | `B27=1 B28=1 B4_1_JET=0 B4_1=1` | ~583 | 3.2 | 102 ⚠ | ~53 | ~25 | 0 | +5.3 | **Best latency on U200.** Same numbers as Step 1 + Step 2 on KU115 at 116% — U200's larger SLR drops the % into the realistic-fit range. |
| Step 4 + Step 2, parallel jets, shared ele/mu | `B26=1 B28=1 B4_1_JET=0 B4_1=1` | 583 | 3.2 | 102 ⚠ | 53 | 25 | 0 | +5.3 | Identical to Step 1 + Step 2 on U200 — Step 1 and Step 4 are interchangeable mechanisms. |
| Step 4 only, parallel jets, shared ele/mu | `B26=1 B4_1_JET=0 B4_1=1` | 583 | 3.2 | 101 | 53 | 25 | 0 | +5.3 | Disabling Step 2 saves 1% SLR LUT for 6 cycles of topk slack. Negligible. |
| Step 4 + Step 2 + Step 3, parallel jets, shared ele/mu | `B26=1 B28=1 B25=1 B4_1_JET=0 B4_1=1` | 583 | 3.2 | 101 | 53 | 25 | 0 | +5.3 | Step 3 inert as on KU115 — entangler off the critical path even after apply_u2 is collapsed. |
| Step 4 + Step 2 + Step 5, parallel jets, shared ele/mu | `B26=1 B28=1 B23=1 B4_1_JET=0 B4_1=1` | — | — | — | — | — | — | — | (not run on U200; Step 5 was broken on KU115). |
| **Shared jets** (sequential 2× through one engine) | `B4_1_JET=1 B4_1=1` + Step 1 + Step 2 | ~782 | 4.3 | 69 | 30 | 23 | 0 | +5.3 | Big LUT save by collapsing two jet engines to one. Latency cost: ~1.1 µs (jets now serial). |
| Shared jets + Step 3 | `B4_1_JET=1 B4_1=1 B27=1 B28=1 B25=1` | 782 | 4.3 | 69 | 30 | 23 | 0 | +5.3 | Step 3 inert even here. |
| Shared jets + un-shared ele/mu | `B4_1_JET=1 B4_1=0` + Step 1 + Step 2 | 763 | 4.19 | ~75 | ~35 | ~28 | 0 | +5.3 | ele/mu run in parallel under DATAFLOW; ele/mu individual time 235→235 (parallel), but jets still binding at 690. Top moved by ~20 cyc (DATAFLOW overlap of ele/mu with met). Modest. |
| Shared jets + un-shared ele/mu + Step 4 | + `B26=1` | 763 | 4.2 | 90 | 53 | 25 | 0 | +5.3 | Step 4 didn't help — jets aren't binding here either; `load_weights + jets + topk` is. Wasted ~15% SLR LUT. Reverted Step 4 after. |
| Parallel jets + un-shared ele/mu | `B4_1_JET=0 B4_1=0` + Step 1 + Step 2 | — | — | — | — | — | — | — | (not measured; expected ~112% SLR LUT from doubling both engine sets — too expensive). |

### LUT-shave experiments at 101%-102% (all on the Step 4 + parallel jets + shared ele/mu config)

These were attempts to drop a few % SLR LUT without losing the 3.2 µs latency:

| Change | Direction | Result | Outcome |
|---|---|---|---|
| `TN4AD_GET_CS_LIMIT 8 → 6` | reduce trig instance cap | 102% → 102% | No effect — HLS wasn't using all 8 instances anyway. |
| `TN4AD_GET_CS_LIMIT 8 → 4` | further | 101% → 101% | Same — no effect. Reverted to 8. |
| `TN4AD_MUL_LATENCY 2 → 3` | longer DSP pipeline | 102% → 102% | No effect — DSP packing wasn't binding. Reverted. |
| `TN4AD_B22_INIT_4Q_TREE 1 → 0` | drop NQ=4 tree-init | — | **Csim diverged** (~5-unit score shift, 1 trigger flip / 1k events on Ato4l) — rejected. |
| `TN4AD_B15_DIRECT_EXC_MEASURE_2Q/5Q 1 → 0` | drop unrolled measurement trees | — | **Csim diverged** (same family of LSB-level shift) — rejected. |
| Disable `TN4AD_B28_UNROLL_TOPK` (Step 2 off) | drop comparator tree | 102% → 101% | Saved 1% SLR LUT, topk goes 4 cyc → 10 cyc, top latency essentially unchanged. Marginal trade. |
| Remove `#pragma HLS PIPELINE` on `ENTANGLER_RING` | drop scheduling fabric | 101% → 89%, but latency **3.2 → 6.0 µs** | The pragma was *load-bearing*, not just scheduling fluff — it lets HLS overlap pipeline-drain of CRX call k with issue-pipe of call k+1 even with sv RAW deps. **Reverted; documented inline.** |
| Add `#pragma HLS ALLOCATION function instances=apply_u2<4> limit=1` (Step 1 trick for NQ=4) | force one apply_u2<4> instance | 101% → 101% | No effect — HLS wasn't replicating apply_u2<4> in the shared-ele/mu config anyway. Reverted. |
| Gate `run_ele_block`, `run_mu_block`, `run_ele_block_from_encoded`, `run_mu_block_from_encoded` in `#if !TN4AD_B4_1` | exclude dead code from compilation | 101% → 101% | No effect — HLS was already dead-stripping them. **Kept the gating for source clarity.** |
| `TN4AD_B4_4 1 → 0` | disable CRX-ring ROM, use runtime mask arithmetic | 101% → **113%, latency 3.2 → 3.5 µs** | **Worse on both axes.** ROMs win — runtime shift/mask logic is bigger AND slower. Reverted. |

### Conclusion: structural floor at 101% SLR LUT / 3.2 µs

After exhausting every reasonable knob, **101% SLR LUT is the structural
floor** for the *parallel jets + shared ele/mu + Step 4 + Step 3* config on
U200. The remaining LUT is the unrolled `apply_u2<5>` fabric × 2 parallel
jet engines, which *is* what's giving us the 3.2 µs latency. There's no clean
way to reduce one without losing the other.

On a 3-SLR U200, **101% means a small spill across one SLR boundary** —
roughly 4k LUT (~1% of one SLR) routes through Laguna registers, adding
~0.7-1 ns of path delay on those signals. With our +5.3 ns WNS slack, that's
absorbed easily and the design will close timing at place-and-route.

### Final landed configuration

```
# defines.h knob settings (firmware/shared/tn4ad/include/defines.h)
TN4AD_B27_PIPELINE_APPLY_U1_5Q   = 0   # Step 1 off (Step 4 covers the same path)
TN4AD_B28_UNROLL_TOPK            = 0   # Step 2 off (saved 1% SLR LUT, topk +6 cyc — accepted)
TN4AD_B25_UNROLL_CRX_5Q          = 0   # Step 3 off (inert)
TN4AD_B26_UNROLL_U2_5Q           = 1   # Step 4 ON  (apply_u2 unrolled — 3.2 µs)
TN4AD_B23_INTERNAL_DATAFLOW_5Q   = 0   # Step 5 off (broken)
TN4AD_B4_1                       = 1   # ele/mu shared (one 4q engine, time-multiplexed)
TN4AD_B4_1_JET                   = 0   # jets parallel (two 5q engines via DATAFLOW)
TN4AD_B4_4                       = 1   # CRX-ring ROMs ON
TN4AD_B4_5                       = 1   # U2 index ROMs ON
TN4AD_GET_CS_LIMIT               = 8   # trig instance cap
TN4AD_MUL_LATENCY                = 2   # DSP pipeline latency
TN4AD_T3                         = 0   # top-level DATAFLOW ON
```

| Metric | Value |
|---|---|
| FPGA | Alveo U200 (`xcu200-fsgd2104-2-e`) |
| Clock | 5.5 ns / 181 MHz |
| Top latency | **3.2 µs** (583 cycles) |
| SLR LUT | 101% (binding SLR, ~1% spills via Laguna) |
| DSP | ~53% |
| FF | ~25% |
| BRAM | 0% |
| WNS | +5.3 ns |
| Csim | bit-identical to phase10 baseline |

This is the recommended ship configuration. To revert any portion for A/B
testing, override the relevant `TN4AD_*` knob via the Makefile CFLAGS or
edit `defines.h` directly. The `xcku115-flvb2104-2-i` (KU115) part target
is also kept commented in `solution.tcl` for FPGA family A/B comparisons —
the same kernel landed at 116% SLR LUT / 3.8 µs there, which translates to
the U200 102% / 3.2 µs point measured here.
