# Latency Improvement Plan — `tn4ad` HLS Kernel

## Context

This is the Vitis HLS kernel for a Quantum Autoencoder (QAE) particle-physics anomaly
detector deployed on a Xilinx KU115 FPGA. Current single-event latency is **8.7 µs**
at a 5.5 ns clock (181 MHz). The goal is to reduce this by parallelising loops and
restructuring the intra-block execution order.

**Key files:**
- Kernel source: `firmware/shared/tn4ad/src/QML_QAE.cc`
- Knob/type definitions: `firmware/shared/tn4ad/include/defines.h`
- Weights header: `firmware/shared/tn4ad/include/qae_jet_split_weights.h`
- Build: `cd firmware/shared/tn4ad && make csim` (simulation) / `make synth` (synthesis)
- Score comparison: `python3 ../../../cpp_inference/scripts/compare_scores.py A.csv B.csv`

**Non-negotiable rule:** After every single change, run `make csim` and confirm
scores are **bit-identical** to the previous build before touching synthesis.
A silent DATAFLOW legality violation or wrong loop ordering produces wrong physics
results. csim is the gate.

---

## Step 1 — PIPELINE `APPLY_U1_5Q` with ALLOCATION cap  *(lowest risk)*

**Why:** The `APPLY_U1_5Q` loop in `run_5q_block_core` (line ~1915) has no PIPELINE
pragma. Adding one previously caused a LUT explosion because HLS replicated
`apply_u2<5>` hardware inside each parallel jet engine. The ALLOCATION pragma below
caps it to one physical instance, preventing replication while still letting HLS
overlap the READ/WRITE phases of consecutive iterations.

**In `defines.h`**, add after the existing knob block (~line 315):
```cpp
#ifndef TN4AD_B27_PIPELINE_APPLY_U1_5Q
#define TN4AD_B27_PIPELINE_APPLY_U1_5Q 0
#endif
```

**In `QML_QAE.cc`**, find `APPLY_U1_5Q` inside `run_5q_block_core` (~line 1915)
and wrap it:
```cpp
#if TN4AD_B27_PIPELINE_APPLY_U1_5Q
    APPLY_U1_5Q: for (int k = 0; k < 5; ++k) {
        #pragma HLS PIPELINE
        #pragma HLS ALLOCATION function instances=apply_u2<5> limit=1
        apply_u2<5>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }
#else
    APPLY_U1_5Q: for (int k = 0; k < 5; ++k) {
        apply_u2<5>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }
#endif
```

**Verify:** `make csim` with knob 0, then knob 1. Scores must be bit-identical.
Then `make synth` — check LUT% on binding SLR stays below 95%.

---

## Step 2 — Unroll `topk_z_score` as a parallel comparator  *(safe, tiny function)*

**Why:** `topk_z_score` (~line 2386) scans 9 trash wires sequentially to find the
top-2 z-scores. The RAW dep on `top1/top2` across iterations prevents true II=1.
Computing all 9 z-scores in parallel then finding the max with a comparator tree
removes the sequential dependency entirely.

**In `defines.h`**, add:
```cpp
#ifndef TN4AD_B28_UNROLL_TOPK
#define TN4AD_B28_UNROLL_TOPK 0
#endif
```

**In `QML_QAE.cc`**, replace the loop body of `topk_z_score`:
```cpp
#if TN4AD_B28_UNROLL_TOPK
    // Step 1: all 9 z-scores in parallel
    score_t zp[QAE_NUM_TRASH];
    #pragma HLS ARRAY_PARTITION variable=zp complete
    TOPK_PARALLEL: for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        #pragma HLS UNROLL
        score_t z = (exc[i] - wire_mu[i]) * wire_inv_sigma[i];
        zp[i] = (z > score_t(0)) ? z : score_t(0);
    }
    // Step 2: find top-2 via comparator network (fully unrolled)
    score_t top1 = 0, top2 = 0;
    TOPK_COMPARE: for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        #pragma HLS UNROLL
        if (zp[i] > top1)      { top2 = top1; top1 = zp[i]; }
        else if (zp[i] > top2) { top2 = zp[i]; }
    }
#else
    score_t top1 = 0, top2 = 0;
    for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        #pragma HLS PIPELINE II=1
        score_t z = (exc[i] - wire_mu[i]) * wire_inv_sigma[i];
        score_t zp = (z > score_t(0)) ? z : score_t(0);
        if (zp > top1) { top2 = top1; top1 = zp; }
        else if (zp > top2) { top2 = zp; }
    }
#endif
```

**Verify:** csim bit-identical, then check synthesis LUT%.

---

## Step 3 — Unroll inner loops of `apply_crx_sparse_shared<5>`  *(big win)*

**Why:** For NQ=5, `apply_crx_sparse_shared` runs 6 sequential phases, each a loop
over N_ACTIVE=8 elements with `PIPELINE II=1` → ~48 cycles per CRX edge × 5 edges
× 2 entangler calls = ~480 cycles per block. All scratch arrays (`in_lo[8]`,
`in_hi[8]`, `out_lo[8]`, `out_hi[8]`) and `sv[32]` are already
`ARRAY_PARTITION complete` (registers, not BRAM), so every loop iteration is a
pure register operation with no memory contention. Unrolling each phase from 8
iterations → 1 cycle (combinatorial) reduces each CRX call to ~6 cycles.

**In `defines.h`**, add:
```cpp
#ifndef TN4AD_B25_UNROLL_CRX_5Q
#define TN4AD_B25_UNROLL_CRX_5Q 0
#endif
```

**In `QML_QAE.cc`**, find `apply_crx_sparse_shared` (~line 397). Inside the
`else if constexpr (NQ == 5)` storage block, replace every `#pragma HLS PIPELINE II=1`
on the 6 phase loops with a guarded pragma:

```cpp
// Apply this replacement to all 6 loops:
// READ_CRX_SHARED_LO, READ_CRX_SHARED_HI,
// GATE_CRX_MUL, GATE_CRX_SHARED (or GATE_CRX_ADD),
// WRITE_CRX_SHARED_LO, WRITE_CRX_SHARED_HI

SOME_PHASE_LOOP: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
    if constexpr (NQ == 5) { /* no pragma — fully unrolled by next line */ }
    #pragma HLS UNROLL
#else
    #pragma HLS PIPELINE II=1
#endif
    ... // loop body unchanged
}
```

**Important:** Apply the `if constexpr (NQ == 5)` guard so NQ=4 (ele/mu, shared
single-instance engine) keeps its PIPELINE behaviour and does not gain extra hardware.

**Verify:** csim bit-identical. Then `make synth` — check LUT% carefully. This is
the highest-LUT change in this plan. If SLR LUT exceeds 95%, reduce scope:
enable only for jet blocks (B4_1_JET=0 path) and keep NQ=4 on PIPELINE.

---

## Step 4 — Unroll inner loops of `apply_u2<5>`  *(big win)*

**Why:** Same argument as Step 3. For NQ=5, HALF=16. Six phase loops
(`READ_U2_LO/HI`, `GATE_U2_MUL`, `GATE_U2`, `WRITE_U2_LO/HI`) × 16 iterations
each → ~96 cycles per `apply_u2` call × 5 wires = ~480 cycles in `APPLY_U1_5Q`.
After unrolling: ~6 cycles per call × 5 wires = ~30 cycles.

**In `defines.h`**, add:
```cpp
#ifndef TN4AD_B26_UNROLL_U2_5Q
#define TN4AD_B26_UNROLL_U2_5Q 0
#endif
```

**In `QML_QAE.cc`**, find `apply_u2` (~line 783). Inside the `else if constexpr
(NQ == 5)` storage block, replace `#pragma HLS PIPELINE II=1` on all 6 phase loops:

```cpp
SOME_PHASE_LOOP: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
    if constexpr (NQ == 5) { }
    #pragma HLS UNROLL
#else
    #pragma HLS PIPELINE II=1
#endif
    ... // loop body unchanged
}
```

Again guard with `if constexpr (NQ == 5)` so NQ=4 is unaffected.

**Verify:** csim bit-identical, then synthesis. Check DSP% as well — HALF=16 unrolled
means 16 parallel complex multiplies per phase, each using DSPs. Current DSP% is ~53%;
this step may push it higher. If DSP exceeds 80%, switch `mul_t` intermediates to
use `AP_TRN` truncation instead of multiplication for the add-only phases.

---

## Step 5 — Internal DATAFLOW in `run_5q_block_core`  *(structural change)*

**Why:** Inside `run_5q_block_core`, `compute_second_stack_with_eta` (Stage 4) reads
only `pt/eta/phi/w` — the same inputs as Stage 1 — and never touches `sv[]`.
It is therefore data-independent of `init_product_state` (Stage 2) and
`entangler_layer` (Stage 3). Adding `#pragma HLS DATAFLOW` at the block level
lets Stages 2+3 and Stage 4 run concurrently, removing Stage 4 from the critical path.

**In `defines.h`**, add:
```cpp
#ifndef TN4AD_B23_INTERNAL_DATAFLOW_5Q
#define TN4AD_B23_INTERNAL_DATAFLOW_5Q 0
#endif
```

**In `QML_QAE.cc`**, add two new helper functions directly above `run_5q_block_core`:

```cpp
// Process A: Stages 1-3. Produces sv[] after first entangler.
static void run_5q_sv_after_entangler0(
    const qae_t pt[5], const qae_t eta[5], const qae_t phi[5],
    const qae_t w[QAE_JET0_W_LEN], qae_t delta, cx_t sv[32]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=sv complete
    cx_t alpha[5], beta[5];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    compute_first_stack_with_eta<5>(pt, eta, phi, w, alpha, beta);
    init_product_state<5>(sv, alpha, beta);
    entangler_layer<5>(sv, delta);
}

// Process B: Stage 4 only. Independent of sv[]. Runs in parallel with A.
static void run_5q_second_stack(
    const qae_t pt[5], const qae_t eta[5], const qae_t phi[5],
    const qae_t w[QAE_JET0_W_LEN],
    cx_t u00[5], cx_t u01[5], cx_t u10[5], cx_t u11[5]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete
    compute_second_stack_with_eta<5>(pt, eta, phi, w, u00, u01, u10, u11);
}
```

**Then replace the body of `run_5q_block_core`:**

```cpp
static void run_5q_block_core(
    const qae_t pt[5], const qae_t eta[5], const qae_t phi[5],
    const qae_t w[QAE_JET0_W_LEN], qae_t delta, qae_t out_exc[2]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=pt complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    #pragma HLS ARRAY_PARTITION variable=w complete

#if TN4AD_B23_INTERNAL_DATAFLOW_5Q
    #pragma HLS DATAFLOW
    cx_t sv[32];
    #pragma HLS ARRAY_PARTITION variable=sv complete
    cx_t u00[5], u01[5], u10[5], u11[5];
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete
    run_5q_sv_after_entangler0(pt, eta, phi, w, delta, sv);   // A
    run_5q_second_stack(pt, eta, phi, w, u00, u01, u10, u11); // B (parallel with A)
    APPLY_U1_5Q: for (int k = 0; k < 5; ++k) {
        apply_u2<5>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }
    entangler_layer<5>(sv, delta);
    measure_2trash_fused<5, 3, 4>(sv, out_exc);
#else
    // Original sequential path — preserved for A/B comparison.
    cx_t alpha[5], beta[5];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    compute_first_stack_with_eta<5>(pt, eta, phi, w, alpha, beta);
    cx_t sv[32];
    #pragma HLS ARRAY_PARTITION variable=sv complete
    init_product_state<5>(sv, alpha, beta);
    entangler_layer<5>(sv, delta);
    cx_t u00[5], u01[5], u10[5], u11[5];
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete
    compute_second_stack_with_eta<5>(pt, eta, phi, w, u00, u01, u10, u11);
    APPLY_U1_5Q: for (int k = 0; k < 5; ++k) {
        apply_u2<5>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }
    entangler_layer<5>(sv, delta);
    measure_2trash_fused<5, 3, 4>(sv, out_exc);
#endif
}
```

**HLS DATAFLOW legality checklist — verify before synthesis:**
- Every variable written by one process and read by another (`sv[]`, `u**[]`) is a
  local array declared in the DATAFLOW region. ✓
- Each process is a separate function call with `#pragma HLS INLINE off`. ✓
- `pt/eta/phi/w` are read-only by both A and B — HLS allows shared read-only inputs. ✓
- No variable is written by more than one process. ✓
- After `make csim`, search the HLS log for `WARNING: [HLS 214-234]` or
  `DATAFLOW pragma ignored` — if present, fix the violation before synthesis.

**Verify:** csim bit-identical. Then synthesis — check latency report for
`run_5q_block_core` cycle count before and after.

---

## After all steps: read the Vitis report

In the Vitis HLS synthesis report, compare these numbers against the 8.7 µs baseline:

```
Synthesis Report → Performance & Resource Estimates
  tn4ad                    → top-level latency (cycles → µs at 5.5 ns/cycle)
  run_5q_block_core        → should show reduction from each step
  apply_crx_sparse_shared  → should collapse after Step 3
  apply_u2                 → should collapse after Step 4

Resource summary:
  LUT%  on binding SLR — keep below 95%
  DSP%                 — keep below 80%
  FF%                  — usually not the bottleneck
```

If LUT% exceeds 95% after Step 3 or Step 4, disable the offending knob and note
the headroom limit. Do not attempt Step 5 if LUT is already at 95%+ — DATAFLOW
ping-pong buffers add register pressure and may push routing over the edge.

---

## Full knob reference

| Knob | Default | Effect |
|---|---|---|
| `TN4AD_B27_PIPELINE_APPLY_U1_5Q` | 0 | PIPELINE + ALLOCATION on APPLY_U1_5Q |
| `TN4AD_B28_UNROLL_TOPK` | 0 | Parallel comparator tree for top-2 z-score |
| `TN4AD_B25_UNROLL_CRX_5Q` | 0 | Unroll N_ACTIVE=8 loops in apply_crx NQ=5 |
| `TN4AD_B26_UNROLL_U2_5Q` | 0 | Unroll HALF=16 loops in apply_u2 NQ=5 |
| `TN4AD_B23_INTERNAL_DATAFLOW_5Q` | 0 | Overlap second_stack with init_product+entangler0 |

Enable one at a time. Verify csim before enabling the next.
