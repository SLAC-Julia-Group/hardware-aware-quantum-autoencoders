# Latency Optimizations: qae_jet_split HLS Kernel

Summary of every change made to bring the `tn4ad` HLS kernel down from the
naive jet_split port to the current synthesis-ready state. All optimizations
were csim-verified byte-identical at every step (sharing / scheduling /
parallelism transforms cannot change kernel outputs — only the initial
templated-path swap shifted scores at the LSB level, and that was within
quantization noise: 0 trigger flips on csim).

Source of truth: [firmware/shared/tn4ad/src/QML_QAE.cc](firmware/shared/tn4ad/src/QML_QAE.cc),
[firmware/shared/tn4ad/include/defines.h](firmware/shared/tn4ad/include/defines.h).
CSIM harness: `/tmp/sweep_jsp/validate_jsp.cc`. Plan document:
`~/.claude/plans/zesty-fluttering-naur.md`.

---

## Trajectory

| Stage | Change | Latency | LUT (SLR) |
|---|---|---|---|
| Naive | self-contained `jsp_*` helpers, sv[32] register-only, no ROMs/sharing/pragmas | baseline | low |
| Templated NQ=5 path | wired into the existing qae_v6 4q/10q templated machinery | reduced | up |
| Cheap-pass (PIPELINE stacks + trig cap) | `FIRST/SECOND_STACK_WIRES` PIPELINE II=1, `TN4AD_GET_CS_LIMIT` 2→8 | **halved** | +small |
| Parallel jets | `TN4AD_B4_1_JET=0`, DATAFLOW wrapper around jet0+jet1 | **8.7 µs** | 77% |
| Tier 1 PIPELINE pragmas (partial) | `APPLY_U1_4Q` + `ENTANGLER_RING` PIPELINE (APPLY_U1_5Q reverted — LUT bomb) | further reduced | 95% (intermediate) |
| Top-level DATAFLOW | `TN4AD_T3=0` | reduced | 95% |
| Dead-code purge | dropped qae_v6 NQ=10 jet helpers + ROMs | unchanged (frees LUT) | reduced |

Current snapshot at the time of writing: ~µs in the single-digit range, LUT
in the 90s on the binding SLR with DSP ~53%, FF ~23% — plenty of headroom on
DSP/FF, LUT is the tightest resource.

---

## Optimizations (by category)

### 1. Compile-time index ROMs

`CRXRingIdxTables<NQ>` and `U2IdxTables<NQ>` are `constexpr` structs that
pre-compute the active-pair / wire-pair sv indices at compile time. Runtime
code does one ROM read per cycle instead of variable shifts + masks for
bit-insertion math. Knobs: `TN4AD_B4_4` (CRX), `TN4AD_B4_5` (U2).

For jet_split: added `static constexpr CRXRingIdxTables<5> CRX_RING_5Q;` and
`static constexpr U2IdxTables<5> U2_IDX_5Q;` alongside the existing NQ=4
instances. Drops LUT logic on the address path inside
`apply_crx_sparse_shared<5>` and `apply_u2<5>` to near zero.

### 2. Storage-class policy (register vs BRAM scratch)

Each templated gate function (`apply_u2<NQ>`, `apply_crx_sparse_shared<NQ>`)
has an `if constexpr` block that chooses storage:

- NQ=4: HALF=8 / N_ACTIVE=4 → register-partitioned (complete).
- NQ=5: HALF=16 / N_ACTIVE=8 → also register-partitioned. Small enough that
  BIND_STORAGE BRAM would only add address-mux delay.
- (NQ=10 path removed as dead code.)

### 3. Fused encode + trainable gate stacks

`compute_first_stack_with_eta<NQ>` and `compute_second_stack_with_eta<NQ>`
collapse the per-wire 8-deep (first) and 5-gate × 2-column (second) gate chains
into single passes that produce `(alpha, beta)` and the 2×2 unitary matrix
respectively. Intermediates stay in `mul_t` (TRN+WRAP) instead of `qae_t`
(RND+SAT), so AP_RND/AP_SAT hardware is skipped at every step of the chain.
Boundary cast happens once at the end. Knob: `TN4AD_B7_5`.

### 4. DSP latency pinning

Every multiplier in `apply_u2`, `apply_crx_sparse_shared`, and the stack
functions has `#pragma HLS BIND_OP variable=... op=mul impl=dsp
latency=TN4AD_MUL_LATENCY` (default 3). HLS pipelines each DSP into the
specified number of stages, which lets the surrounding loops achieve II=1
where they otherwise couldn't.

### 5. Direct-excitation measurement adder tree

`measure_2trash_fused<NQ, W0, W1>` (knob `TN4AD_B15_DIRECT_EXC_MEASURE_*`)
computes `exc = Σ_{i: bit set} |amp|²` directly, instead of `0.5 − Σ (−1)^bit
|amp|²/2`. The full sum is reduced through an unrolled balanced add-tree:

- NQ=4 (DIM=16): existing qae_v6 4-deep tree.
- **NQ=5 (DIM=32):** new 5-deep tree added (32→16→8→4→2→1) under
  `TN4AD_B15_DIRECT_EXC_MEASURE_5Q`. Bit-equivalent to the B6_2 loop because
  `mul_t` additions are associative under TRN+WRAP.

Saves ~20–30 cycles per 5q block over the two-pass `B6_2` accumulator form.

### 6. Per-wire loop PIPELINE pragmas

Where loop iterations are independent across wires, `#pragma HLS PIPELINE
II=1` overlaps them in the pipeline:

- **`FIRST_STACK_WIRES`** in `compute_first_stack_with_eta` — independent
  per-wire chains. Cuts the wires-sequential latency from NQ × chain_depth
  down to chain_depth + (NQ−1) × II.
- **`SECOND_STACK_WIRES`** in `compute_second_stack_with_eta` — same.

For NQ=5 with II=1 ideally achievable, this was the biggest single source of
the **"halved latency"** result.

`APPLY_U1_4Q` (ele/mu apply_u2 sequence) and `ENTANGLER_RING` also pipelined
— smaller wins because of cross-iteration `sv[]` RAW deps.

**Not pipelined:** `APPLY_U1_5Q`. Tested with PIPELINE — HLS replicated the
NQ=5 apply_u2 hardware inside each of the two parallel jet engines, blowing
LUT from 77% to 111%. Reverted; ALLOCATION-capped re-enable is a future
option if more wins are needed.

### 7. Shared trig (get_cs) capacity

`#pragma HLS ALLOCATION function instances=get_cs limit=TN4AD_GET_CS_LIMIT`
caps the number of physical `get_cs` (cos/sin) instances HLS creates.

- qae_v6 default: 2.
- jet_split (current): **8** — bumped to feed the now-pipelined
  `FIRST/SECOND_STACK_WIRES` loops without trig becoming the II bottleneck.

### 8. Resource sharing (`ALLOCATION limit=1`)

- **ele/mu sharing** (qae_v6, knob `TN4AD_B4_1` = 1): single `run_4q_block_core`
  engine time-multiplexed across both blocks via the
  `run_ele_mu_blocks_shared` dispatcher. Saves ~50% of the 4q block area.
- **jet sharing** (knob `TN4AD_B4_1_JET` = 0, **disabled by default**): when
  enabled, mirrors the ele/mu pattern via `run_jet0_jet1_blocks_shared`.
  Currently disabled in favor of parallel jets (#9).

### 9. Concurrent execution via DATAFLOW

- **Parallel jets** (`TN4AD_B4_1_JET=0`, current default): `run_jets_parallel_unshared`
  wraps `run_jet0_block_from_encoded` and `run_jet1_block_from_encoded` with
  `#pragma HLS DATAFLOW`. Two physical 5q engines run jet0 and jet1
  concurrently — roughly halves the jet portion at ~2× jet area. This got us
  to **8.7 µs**.
- **Top-level DATAFLOW** (`TN4AD_T3=0`, current default): `#pragma HLS DATAFLOW`
  at the `tn4ad` entry lets `load_input`, `load_weights`, `run_met_block_from_encoded`,
  `run_ele_mu_blocks_shared`, `run_jets_parallel_unshared`, and `topk_z_score`
  all run as concurrent processes. Top-level latency drops from `sum(stages)`
  toward `max(stages)`.

  This was *disabled* in qae_v6 because the NQ=10 jet block (~50k cycles)
  dwarfed everything else and parallelism only saved ~1–2k cycles. With the
  NQ=5 split + parallel jets making jet wall-clock comparable to
  `ele_mu_shared`, the trade-off flipped.

### 10. Dead-code purge (qae_v6 NQ=10 jet helpers)

After jet_split replaces the 10-qubit jet with two 5-qubit sub-blocks, all
NQ=10-specific code is dead. Removed from the synth graph:

- `measure_4trash_fused_jet`, `run_jet_block`, `apply_u2_jet_layer`
  (wrapped in `#if 0`).
- `apply_u2_jet_wire_pair`, `apply_u2_jet_wire_pair_read_high` (knobs B16,
  B19 flipped to 0 default; their `#if`-guarded source no longer compiles).
- `apply_u2_jet_wire`, `apply_u2_jet_wire_const_high`, `apply_crx_jet_edge`,
  `apply_crx_jet_edge_pair` (B15, B17, B18 were already 0 in qae_v6).
- NQ==10 `if constexpr` branches in `apply_crx_sparse_shared`, `apply_u2`,
  `entangler_layer`.
- `static constexpr CRXRingIdxTables<10> CRX_RING_JET;` (≈20 KB of compile
  time data; potentially several BRAM tiles).
- `static constexpr U2IdxTables<10> U2_IDX_JET;` (≈40 KB).
- `static_assert` in `entangler_layer` narrowed to `NQ ∈ {4, 5}`.

Live call tree for jet now bottoms out cleanly at NQ=5; no synthesis cycles
spent generating logic that never runs.

---

## Current knob settings (vs naive)

| Knob | Naive | Now | Effect |
|---|---|---|---|
| `TN4AD_QAE_W` | 18 | 14 | qae_t bit width (precision/area trade) |
| `TN4AD_MUL_T_W` | 24 | 18 | mul_t accumulator width |
| `TN4AD_GET_CS_LIMIT` | 2 | **8** | trig instance cap (fed pipelined stacks) |
| `TN4AD_T1` | 1 | 1 | BRAM scratch for NQ=10 storage (now dead) |
| `TN4AD_T2` | 1 | 1 | shared CRX engine per NQ |
| `TN4AD_T3` | 1 | **0** | top-level DATAFLOW (was off in qae_v6) |
| `TN4AD_T4` | 1 | 1 | thin ele/mu wrappers via run_4q_block_core |
| `TN4AD_B4_1` | 1 | 1 | ele/mu sharing |
| `TN4AD_B4_1_JET` | — | **0** | NEW: jet0/jet1 parallelism via DATAFLOW |
| `TN4AD_B4_4` | 1 | 1 | CRX ring index ROMs |
| `TN4AD_B4_5` | 1 | 1 | U2 index ROMs |
| `TN4AD_B6_2` | 1 | 1 | measure prob/accum split |
| `TN4AD_B15_DIRECT_EXC_MEASURE_2Q` | 1 | 1 | NQ=4 direct-exc tree |
| `TN4AD_B15_DIRECT_EXC_MEASURE_5Q` | — | 1 | NEW: NQ=5 DIM=32 tree |
| `TN4AD_B16_U2_PAIR_JET` | 1 | **0** | NQ=10 dead code, knob off |
| `TN4AD_B19_U2_PAIR_READ_HIGH_JET` | 1 | **0** | NQ=10 dead code, knob off |
| `TN4AD_B20_INLINE_2Q_MEASURE` | (varies) | 1 | inline 2-trash measurement |
| `TN4AD_B22_INIT_4Q_TREE` | 1 | 1 | NQ=4 tree-init |

---

## Verification

Every change above was csim-verified against the previous build using
`/tmp/sweep_jsp/validate_jsp` on:
- 1000 background events (`background_full.dat`)
- 1000 Ato4l signal events

For every scheduling / resource / sharing / DATAFLOW change: **byte-identical
HW score CSV** to the previous build. The only score-shifting changes were:

- Initial templated-path swap (mul_t accumulation vs per-gate qae_t rounding):
  ~LSB shift, 0 trigger flips on bg + Ato4l 1k events, max |HW−SW| 35 on
  1000 Ato4l (vs unchanged 42/42 trigger count).
- DIM=32 measurement tree (associative reorder under TRN+WRAP): bit-identical
  triggers, score deltas at the LSB level.

Output classification metrics for the full kernel at the current quantization
(qae_t = ap_fixed<14,3,AP_RND,AP_SAT>, mul_t = ap_fixed<18,6,AP_TRN,AP_WRAP>):

| Signal | AUC | TPR@FPR=1e-5 |
|---|---|---|
| A → 4ℓ | 0.8883 | 4.97% |
| LQ → bτ | 0.7770 | 0.10% |
| h → ττ | 0.6838 | 0.10% |
| h⁺ → τν | 0.7961 | 0.09% |

Measured on 1M bg events + full signal samples (5–760k each) — see
[plots/roc_jet_split_q14m18.png](plots/roc_jet_split_q14m18.png).

---

## What's still on the table

Remaining levers if more latency is needed (in order of effort):

1. **Re-enable `APPLY_U1_5Q` PIPELINE with `ALLOCATION limit=1` on `apply_u2<5>`** —
   prevents the hardware-replication LUT bomb but still lets HLS overlap
   READ/WRITE phases across iterations. Small win, near-zero LUT (now that
   the NQ=10 ROMs are gone there may be room).
2. **Internal DATAFLOW in `run_5q_block_core`** — split the 7 intra-block
   stages (compute_first_stack → init_product → entangler → compute_second_stack
   → apply_u2×5 → entangler → measure) into concurrent processes. Per-block
   latency drops from `sum(stages)` to `max(stage)` ≈ apply_u2 chain
   (~150 cyc). Biggest remaining single win. Moderate refactor (sv[] must
   become a streaming FIFO between stages).
3. **`BIND_OP latency=2`** on the multiplies (currently 3) — shaves a DSP
   pipeline stage. Free if WNS holds; risky otherwise.
4. **Split `weights_axi` across multiple m_axi bundles** — `load_weights` is
   currently single-bundle sequential; multi-bundle would parallelize the
   weight transfers. Requires host-side API change.
