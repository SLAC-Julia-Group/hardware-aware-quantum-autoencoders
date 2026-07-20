// include/defines.h
//
// Architecture + fixed-point config for the FINAL deployed QAE:
//   - encoder: A6 (CRX entangler, RING topology, trainable per-block entangler δ,
//     depth 2, ansatz="ablation", local rotations = [RX, RZ])
//   - head:    per-wire top-2 z-score (same as qae_v4 — bit-exact validated)
//
// Source of truth: qvae/models/quantum_encoding.py (norm_scheme="physics")
// Reference C++:   qvae/cpp_inference/qae_v6/src/qae_v6_inference_ref.cpp
//                  (vendored alongside as src/qae_v6_inference_ref.cpp +
//                   include/qae_v6_*.h for the in-process csim HW vs SW check)
//
// Differences vs the legacy qae_v4 that used to live here:
//   - apply_crx in the entangler (not the diagonal apply_crz). CRX actually
//     mixes amplitudes across the target bit when control = |1⟩.
//   - RING topology (extra wrap edge n-1 → 0 per layer), not LINE.
//   - Per-block trainable δ scalar added to π/2 for the CRX angle.
//   - score_t widened: v6 inv_sigma reaches ~4.3e3 (was ~1.3e3 in v4) so the
//     top-2 z-score sum needs 15 integer bits (range ±16384) instead of 14.
//
// Physics normalization, trash-wire ordering, and 9-dim top-2 z-score head
// are identical to qae_v4.
#ifndef DEFINES_H
#define DEFINES_H

#include <ap_int.h>
#include <ap_fixed.h>

/// Type definitions
typedef float data_t;
#define INPUT_FEATURES 57

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Physics normalization (raw physics -> gate angle), matches
// quantum_encoding.py norm_scheme="physics":
//   pt:  clip( log(max(pt,1e-6)+1) / PT_LOG_MAX, 0, 1 ) * pi   -> [0, pi]
//   eta: clip( eta / ETA_MAX, -1, 1 ) * pi                     -> [-pi, pi]
//   phi: clip( phi, -pi, pi )
// Applied in Test.cc::load_input; the kernel receives PRE-NORMALIZED angles.
const data_t QAE_PT_LOG_MAX = data_t(8.0);
const data_t QAE_ETA_MAX    = data_t(3.0);

// Encoded-input AXI port shape (19 particle sites × 3 features each:
// [met][ele0..3][mu0..3][jet0..9], each (pt, eta, phi) — MET eta slot unused).
#define SMPO_INPUT_SITES 19
#define SMPO_PHYS_IN 3

// ===== Fixed-point types =====
// Quantum part (statevector amplitudes, cos/sin trig, normalized angles in
// [-pi,pi], per-wire excitations in [0,1]). 3 integer bits cover ±pi; the
// fractional bits resolve the tiny trash-wire excitations that the per-wire
// z-score head amplifies by inv_sigma (up to ~4.3e3 for the ele1 wire).
//
// TN4AD_QAE_W is parameterised so you can A/B different widths for the
// precision/latency tradeoff. Lower widths shrink the multipliers (a 24x24
// needs 2 DSP48s or longer latency, while 18x18 fits one DSP natively),
// which often closes the critical path on the gate math. Validate with the
// full csim sweep before committing.
//   24 bit (default): precision ~5e-7, ~460x headroom vs sigma_min=2.3e-4
//   20 bit:           precision ~8e-6, ~30x headroom — almost certainly safe
//   18 bit:           precision ~3e-5, ~8x headroom — likely safe
//   16 bit:           precision ~1.2e-4, ~2x headroom — borderline
#ifndef TN4AD_QAE_W
#define TN4AD_QAE_W 10    // Aggressive: 14-bit qae_t paired with mul_t=18. Quant sweep
                          // showed TPR@FPR=1e-5 within ~0.6% of baseline, AUC ≤2.4% drop;
                          // trigger-flip rate ~7e-5 at T=407 vs SW reference. Override
                          // -DTN4AD_QAE_W=18 to revert.
#endif
typedef ap_fixed<TN4AD_QAE_W, 3, AP_RND, AP_SAT> qae_t;

// Scoring head: per-wire inv_sigma reaches ~4.3e3 in v6 (vs ~1.3e3 in v4),
// so the summed top-2 z-score can reach ~5.5e3. 15 integer bits give ±16384
// range with ~3x headroom; remaining bits are fractional.
// Parameterized so we can sweep score precision independently of qae_t.
#ifndef TN4AD_SCORE_W
#define TN4AD_SCORE_W 32
#endif
#ifndef TN4AD_SCORE_INT_W
#define TN4AD_SCORE_INT_W 15
#endif
typedef ap_fixed<TN4AD_SCORE_W, TN4AD_SCORE_INT_W, AP_RND, AP_SAT> score_t;

// Complex amplitude for statevector simulation
struct cx_t {
    qae_t re;
    qae_t im;
};

// ===== QAE (A6) architecture =====
// qae variant (A6_depth1_rx_only_no_reupload): single trainable layer,
// only RX trainable per wire (no RZ), and NO per-layer data re-upload — the
// encoder calls encode ONCE at the start of every block, then applies one
// RX-per-wire + the CRX/ring entangler. ~95 gates/event vs ~282 for the
// previous qae_jet_split build.
#define QAE_DEPTH 1                                // single trainable layer (was 2)
#define QAE_NROT 1                                 // only RX trainable per wire (was [RX, RZ])
#define QAE_NUM_TRASH 9                            // met1 + ele2 + mu2 + jet0_2 + jet1_2
#define QAE_TOPK 2                                 // sum of top-2 positive per-wire z-scores
#define QAE_ENTANGLER_BASE_ANGLE (M_PI / 2.0)      // shared base; per-block δ added

// Trigger threshold on the top-2 z-score anomaly score. Calibrated to the
// FPR=1e-5 tail of the qae background distribution (2M-event bg test).
#define QAE_TRIGGER_THRESHOLD score_t(435.493029)

// QAE encoder RX angles + per-wire scoring stats + 4 trainable δ scalars
// are flat-packed into weights1_data (offsets below). Trainable angles are
// RAW (the kernel applies cos/sin via get_cs, same as the data-encoding
// gates). Layout (qae, 1-4-4-5-5 partition, depth=1, nrot=1):
//   [0]       MET_W[1]    = encoder.weights.block0, shape (1,1,1) -> single RX angle
//   [1..4]    ELE_W[4]    = encoder.weights.block1, shape (1,4,1) -> (d*4+k)*1+0
//   [5..8]    MU_W[4]     = encoder.weights.block2, shape (1,4,1)
//   [9..13]   JET0_W[5]   = encoder.weights.block3, shape (1,5,1) -> (d*5+k)*1+0  (jets 0..4)
//   [14..18]  JET1_W[5]   = encoder.weights.block4, shape (1,5,1)                  (jets 5..9)
//   [19..27]  WIRE_MU[9]        per-wire bg mean  (met,ele0,ele1,mu0,mu1,jet0_0,jet0_1,jet1_0,jet1_1)
//   [28..36]  WIRE_INV_SIGMA[9] per-wire 1/sigma, same order
//   [37]      DELTA_ELE   trainable δ added to π/2 for the ele block's CRX entangler
//   [38]      DELTA_MU    same, mu block
//   [39]      DELTA_JET0  same, jet0 block
//   [40]      DELTA_JET1  same, jet1 block
//   (MET block has no entangler — no δ needed)
#define QAE_MET_W_OFFSET            0
#define QAE_ELE_W_OFFSET            1
#define QAE_MU_W_OFFSET             5
#define QAE_JET0_W_OFFSET           9
#define QAE_JET1_W_OFFSET          14
#define QAE_WIRE_MU_OFFSET         19
#define QAE_WIRE_INV_SIGMA_OFFSET  28
#define QAE_DELTA_ELE_OFFSET       37
#define QAE_DELTA_MU_OFFSET        38
#define QAE_DELTA_JET0_OFFSET      39
#define QAE_DELTA_JET1_OFFSET      40
#define QAE_WEIGHTS_TOTAL          41

#define QAE_MET_W_LEN  1
#define QAE_ELE_W_LEN  4
#define QAE_MU_W_LEN   4
#define QAE_JET0_W_LEN 5
#define QAE_JET1_W_LEN 5

// Backwards-compat aliases for the qae_v6 (10-qubit jet) kernel helpers that
// were left in place after the jet_split port — they are no longer called
// from the tn4ad call tree (and will not be called by qae either) but
// still need to compile against the templated kernel.
#define QAE_JET_W_LEN 10
#define QAE_JET_W_OFFSET 9
#define QAE_DELTA_JET_OFFSET 39

// ===== Batch 3: timing / resource cleanup knobs =====
// Toggleable so each experiment can be reported separately in Vitis. All
// default to 1 (the recommended "all fixes applied" state). To A/B a single
// experiment, override from the Makefile, e.g.:
//   make CFLAGS="$$CFLAGS -DTN4AD_T1=0"     // disable BRAM scratch only
//   make CFLAGS="$$CFLAGS -DTN4AD_T2=0 -DTN4AD_T4=0"
//
// None of these change the A6 model semantics (no architecture change, no
// weight change, no head change). They only change how HLS lowers the
// existing kernel into hardware.
#ifndef TN4AD_T1
#define TN4AD_T1 1   // BIND_STORAGE BRAM on apply_u2 / apply_crx scratch arrays
#endif
#ifndef TN4AD_T2
#define TN4AD_T2 1   // One shared CRX engine per NQ (runtime control/target) instead of N template instances
#endif
#ifndef TN4AD_T3
#define TN4AD_T3 0   // jet_split latency pass v2: T3=0 → top-level DATAFLOW on. Was justified-off in qae_v6 because the NQ=10 jet block (~50k cycles) dwarfed met+ele/mu (~600 cycles), so parallelism saved only ~1-2k cycles for big LUT cost. With B4_1_JET=0 the jet wall-clock is now one 5q-block-time, comparable to ele_mu_shared — so concurrency saves the smaller of the two. Override -DTN4AD_T3=1 to revert if LUT regresses.
#endif
#ifndef TN4AD_T4
#define TN4AD_T4 1   // Share the 4-qubit block runner between ele and mu (one HLS instance, called twice)
#endif

// ===== Batch 4: real sharing + ROM indexing + shared trig =====
// Batch 3's T4 wrappers turned out to still produce two 111k-LUT ele/mu
// modules in the HLS report, so these knobs go after T4 to actually merge
// ele/mu hardware (B4_1), share the trig pipeline (B4_2), and replace
// runtime CRX/u2 bit-insertion math with precomputed ROMs (B4_4 / B4_5).
//
// When B4_1=1, the Batch 3 T4 wrappers are bypassed entirely — the dispatcher
// takes over. Set both to 0 to fall back to original Batch 2 separate ele/mu.
#ifndef TN4AD_B4_1
#define TN4AD_B4_1 0   // Un-shared ele/mu (parallel under T3=0 DATAFLOW). With B4_1_JET=1 below, lowest-latency-under-100%-LUT landing: ~4.19 µs / ~75% SLR LUT on U200.
#endif
// jet_split latency pass: control jet0/jet1 sharing separately from ele/mu so
// the area-for-latency trade can be made independently. B4_1_JET=1 mirrors the
// ele/mu behaviour (one shared engine, sequential jets). B4_1_JET=0 runs the
// two jet blocks under a DATAFLOW wrapper with their own physical engines —
// roughly halves the jet wall-clock at ~2× jet area.
// U200 LUT shave: flipped to 1 to drop the second 5q engine. Jet wall-clock
// goes from 345 → ~690 cyc; top ≈ max(690, 475) + overhead → ~4 µs. Halves
// jet LUT (which with Step 1 + Step 2 was the dominant consumer).
#ifndef TN4AD_B4_1_JET
#define TN4AD_B4_1_JET 0   // 0 = parallel jets (two physical 5q engines, jet0/jet1 run concurrently under top-level DATAFLOW). qae at B4_1_JET=1 was 273 cyc / 55% SLR LUT; flipping to parallel should ~halve jet-path latency for ~+15-20% LUT (well under 100%). 1 = shared one 5q engine. Jet_split-era number (depth=2): parallel cost ~3.2 µs / 102% — qae halved the gates so the headroom is back.
#endif
#ifndef TN4AD_B4_2
#define TN4AD_B4_2 1   // Shared get_cs: non-inlined + ALLOCATION limit=1 — stops trig duplication across blocks
#endif
#ifndef TN4AD_B4_4
#define TN4AD_B4_4 1   // CRX ring-edge index ROMs — replaces runtime mask arithmetic. (Tested 0 on U200: SLR LUT 101%→113% AND latency 3.2→3.5 µs. ROMs win on both axes — keep 1.)
#endif
#ifndef TN4AD_B4_5
#define TN4AD_B4_5 1   // apply_u2 per-wire index ROMs — replaces runtime stride/mask arithmetic
#endif

// ===== Batch 5: timing closure =====
// LUT/DSP/BRAM now fit (SLR ~64%), but timing is still ~6.6 ns vs 5.50 ns
// target. Critical path is in apply_u2's complex multiply-add chain (failing
// modules are run_ele_mu_blocks_shared and run_jet_block_from_encoded, both
// dominated by apply_u2). B5_1 breaks that chain by splitting GATE_U2 into
// separate MUL and ADD pipeline stages with BRAM-backed scratch arrays
// between them. Bit-equivalent (same qae_t intermediates, just registered
// between stages); costs ~5k cycles in jet for the extra pass.
// Batch 7 reverts: B5_1, B6_1, B6_2 are all OFF by default. Vitis showed:
//   - B5_1 (apply_u2 MUL/ADD split): added ~5k cycles but WNS didn't budge.
//   - B6_1 (CRX MUL/ADD split): made WNS WORSE (-1.16 ns → -2.57 ns), almost
//     certainly because the BRAM-backed partial arrays + address mux on the
//     4q path created longer paths than the original combinational chain.
//   - B6_2 (measurement prob/accum split): same family of change; reverted
//     out of an abundance of caution alongside B6_1.
// Flags remain in the file for A/B re-testing. To turn one back on for a
// targeted experiment: `make CFLAGS="$$CFLAGS -DTN4AD_B5_1=1"`.
#ifndef TN4AD_B5_1
#define TN4AD_B5_1 0   // Split apply_u2's GATE_U2 into MUL and ADD pipeline stages
#endif
#ifndef TN4AD_B6_1
#define TN4AD_B6_1 0   // Split apply_crx_sparse_shared GATE into MUL + ADD stages
#endif
#ifndef TN4AD_B6_2
#define TN4AD_B6_2 1   // Split measurement scans into prob[] + accumulator stages (Batch 12: re-enabled — Vitis flagged measure_2trash_fused as the worst path on ele/mu; the split breaks the mul→add→cond→add chain inside one cycle)
#endif

// ===== Batch 15: bank-safe in-place hot kernels + direct excitation measurement =====
// These preserve the A6 model and tn4ad interface, but remove extra staged
// read/gate/write passes where cyclic banking guarantees the paired statevector
// amplitudes sit in different banks. Same-bank jet wires/edges deliberately
// fall back to the staged kernels so HLS is never asked for unsafe dual-access.
#ifndef TN4AD_B15_U2_INPLACE_JET
#define TN4AD_B15_U2_INPLACE_JET 0   // Experimental: jet apply_u2 in-place for wires 0..3; default off after csynth timing A/B
#endif
#ifndef TN4AD_B15_CRX_INPLACE_JET
#define TN4AD_B15_CRX_INPLACE_JET 0  // Experimental: jet CRX in-place for target wires 0..3; default off after csynth timing A/B
#endif
#ifndef TN4AD_B15_DIRECT_EXC_MEASURE
#define TN4AD_B15_DIRECT_EXC_MEASURE 1 // Master switch for direct excitation measurement variants
#endif
#ifndef TN4AD_B15_DIRECT_EXC_MEASURE_2Q
#define TN4AD_B15_DIRECT_EXC_MEASURE_2Q 1 // B21 timing retry: fully unrolled direct 4q trash excitation to remove MEAS_2TRASH pipeline call path
#endif
#ifndef TN4AD_B15_DIRECT_EXC_MEASURE_5Q
#define TN4AD_B15_DIRECT_EXC_MEASURE_5Q TN4AD_B15_DIRECT_EXC_MEASURE // 5q (jet0/jet1) direct trash excitation — DIM=32 unrolled adder tree
#endif
#ifndef TN4AD_B15_DIRECT_EXC_MEASURE_JET
#define TN4AD_B15_DIRECT_EXC_MEASURE_JET TN4AD_B15_DIRECT_EXC_MEASURE // Jet direct measurement halves the 1024-state scan latency
#endif

// ===== Batch 16: pair-staged bank-safe jet kernels =====
// Middle ground between staged read/read/gate/write/write and full in-place.
// For cyclic-bank-safe jet wires, combine the two reads and the two writes,
// but keep the gate as a separate pipeline to protect timing.
#ifndef TN4AD_B16_U2_PAIR_JET
#define TN4AD_B16_U2_PAIR_JET 0  // DEAD: NQ=10 jet helper. Was 1 in qae_v6; flipped to 0 in jet_split since run_jet_block is #if 0.
#endif

// ===== Batch 17: const-index high-wire jet U2 =====
// For jet wires 4..9, keep the conservative five-stage U2 schedule but
// specialize the wire at compile time. This removes the runtime wire ROM/index
// mux from the remaining worst timing path without changing the public API.
#ifndef TN4AD_B17_U2_CONST_HIGH_JET
#define TN4AD_B17_U2_CONST_HIGH_JET 0  // A/B: improves local slack but costs ~3.1k top cycles; keep disabled
#endif

// ===== Batch 18: pair-staged low-target jet CRX =====
// Pair lo/hi read and write for cyclic-bank-safe low-target jet CRX edges.
#ifndef TN4AD_B18_CRX_PAIR_LOW_JET
#define TN4AD_B18_CRX_PAIR_LOW_JET 0  // A/B: saves cycles but misses 5.5ns/0.2ns timing; keep disabled
#endif

// ===== Batch 19: high-wire jet U2 paired reads =====
// For jet wires 4..9, lo/hi amplitudes live in the same cyclic bank, so writes
// stay split. Reads can still be paired on the two-port bank, saving one 512-pass
// per high-wire U2 without the B17 extra MUL/ADD scratch stage.
#ifndef TN4AD_B19_U2_PAIR_READ_HIGH_JET
#define TN4AD_B19_U2_PAIR_READ_HIGH_JET 0  // DEAD: NQ=10 jet helper. Same reason as B16.
#endif

// ===== Batch 20: inline tiny 4q trash measurement wrapper =====
// The inner 2-trash measurement pipelines have positive slack, but HLS reports
// the non-inlined wrapper call as the top 4q timing path. Inline the helper so
// run_4q_block_core can absorb that boundary.
#ifndef TN4AD_B20_INLINE_2Q_MEASURE
#define TN4AD_B20_INLINE_2Q_MEASURE 1
#endif

// ===== Batch 22: 4q tensor-product tree initializer =====
// Direct 2Q measurement moved the top path to init_product_state<4>. The generic
// initializer is an NQ-deep complex multiply chain; for NQ=4, precompute two
// 2-qubit products and combine them so the timing path sees a shallower tree.
#ifndef TN4AD_B22_INIT_4Q_TREE
#define TN4AD_B22_INIT_4Q_TREE 1   // (tested 0 for LUT shave but it changes qae_t rounding order → ~5-unit mean score shift + trigger flips on Ato4l; reverted.)
#endif
// NQ=5 counterpart of B22_INIT_4Q_TREE: split (0,1) and (2,3) pair products
// off-line, then combine with the 5th wire in the 32-amp output loop. Cuts
// the in-pipeline chain depth from ~5 cmults (generic) to 2, shaving ~10-15
// cyc off the jet block init stage. Costs a few partial-product registers.
#ifndef TN4AD_B22_INIT_5Q_TREE
#define TN4AD_B22_INIT_5Q_TREE 1
#endif

// ===== Batch 23: split jet U2 layer control =====
// Keep the B16/B19 jet U2 kernels, but put the ten-call layer behind its own
// non-inlined helper so run_jet_block does not drive all U2-stage control from
// one high-fanout FSM state.
#ifndef TN4AD_B23_SPLIT_JET_U2_STAGE
#define TN4AD_B23_SPLIT_JET_U2_STAGE 1
#endif

// ===== Batch 8: timing knobs (Steps 4/5/6 from the recovery plan) =====
//
// All gated for A/B testing. The defaults turn each on at the most
// conservative setting (Step 4: limit=1 → no change from Batch 4; Step 6:
// latency=3 → no change). Step 5 is the substantive one — it changes
// intermediate types from qae_t to a wider TRN/WRAP acc_t, removing the
// AP_RND/AP_SAT hardware from every intermediate multiply/add. Numerics
// shift slightly (different rounding points); validated by csim.
//
// Override examples:
//   make CFLAGS="$$CFLAGS -DTN4AD_GET_CS_LIMIT=2"
//   make CFLAGS="$$CFLAGS -DTN4AD_MUL_LATENCY=4"
//   make CFLAGS="$$CFLAGS -DTN4AD_B7_5=0"          // disable acc_t
#ifndef TN4AD_GET_CS_LIMIT
#define TN4AD_GET_CS_LIMIT 16   // ALLOCATION limit for get_cs. Tested 6 and 4 on U200 — both no-op SLR LUT-wise. HLS wasn't using all 8 anyway, so 8 is fine. Keep at 8 for maximum encoder-pipeline scheduling freedom.
#endif
#ifndef TN4AD_MUL_LATENCY
#define TN4AD_MUL_LATENCY 1    // DSP multiplier BIND_OP latency. Tested 3 on U200 — no SLR LUT effect (DSP packing wasn't binding). Reverted to 2 for shorter DSP pipelines → fewer cycles per apply_u2/compute_stack call.
#endif

// ============================ LATENCY_IMPROVEMENT_PLAN knobs ============================
// Steps 1-5 from LATENCY_IMPROVEMENT_PLAN.md. All default OFF. Enable one at a
// time to measure synth impact (LUT, DSP, FF, WNS, top-level latency cycles).

// Step 1: PIPELINE the APPLY_U1_5Q loop with an ALLOCATION limit on apply_u2<5>
// so HLS can overlap iteration READ/WRITE phases without replicating hardware.
// SYNTH ISOLATED (KU115): 5.0→3.833 µs but SLR LUT 95%→115% (over guard).
// SYNTH +B28 (KU115): 689 cyc / 3.789 µs / SLR LUT 116%.
// CURRENT: ON (Step 1 + Step 2 combo, FPGA = Alveo U200).
#ifndef TN4AD_B27_PIPELINE_APPLY_U1_5Q
#define TN4AD_B27_PIPELINE_APPLY_U1_5Q 1
#endif

// Step 2: parallel comparator tree for top-2 z-score (removes sequential RAW
// dep on top1/top2 across 9 trash wires).
// SYNTH ISOLATED (KU115): 912 cyc / 5.0 µs / SLR LUT 96% / topk_z_score 7 cyc.
// SYNTH +B27 (KU115): 689 cyc / 3.789 µs / SLR LUT 116%.
// SYNTH +B26 (KU115): 689 cyc / 3.78 µs / SLR LUT 116%.
// CURRENT: ON (Step 1 + Step 2 combo, FPGA = Alveo U200).
#ifndef TN4AD_B28_UNROLL_TOPK
#define TN4AD_B28_UNROLL_TOPK 1
#endif

// Step 3: UNROLL the 6 phase loops in apply_crx_sparse_shared.
// SYNTH ISOLATED v1 (KU115): 912 cyc / 5.016 µs / SLR LUT 95% — flat.
// SYNTH ISOLATED v2 (KU115): same — HLS *did* unroll (apply_crx_sparse_shared_5_s
// 8 cyc, _4_s 4 cyc) but entangler off the critical path. Step 3 was inert
// because APPLY_U1 chain dominated.
// CURRENT: ON. With B4_1_JET=1 (shared jets) and B27=1 (Step 1, apply_u2 ≈ 9 cyc),
// the entangler's 72 cyc is now a meaningful share of run_5q_block_core. Step 3
// should save ~30 cyc per entangler call × 2 calls × 2 jets = ~120 cyc on jets.
#ifndef TN4AD_B25_UNROLL_CRX_5Q
#define TN4AD_B25_UNROLL_CRX_5Q 1   // Unroll the inner N_ACTIVE-iter loops in apply_crx_sparse_shared (READ/GATE_MUL/GATE_ADD). At qae B4_1_JET=0 / 72% LUT baseline, drops ~6 cyc per CRX call × 5 ring edges per jet block ≈ ~25-30 cyc off jet0/jet1 and ~10-15 cyc off ele/mu. Cost: ~5-10% LUT for the parallel mul/add hardware per CRX engine.
#endif

// Step 4: UNROLL the 6 phase loops in apply_u2. Reverted to 0 — when paired
// with B27 + B4_1_JET=1 it cost 10-15% SLR LUT and 0 latency (jets weren't
// binding the critical path; load_weights was). Effectively redundant with
// Step 1 (B27) for the shared-jet config.
#ifndef TN4AD_B26_UNROLL_U2_5Q
#define TN4AD_B26_UNROLL_U2_5Q 1
#endif

// Step 5: internal DATAFLOW in run_5q_block_core. SYNTH RESULT: 872 cyc /
// 4.8 µs / LUT 150% (!!) / DSP 68% / FF 44%; jet block 665 (worse!) — the
// apply_u2 loop + 2nd entangler + measure left outside the two new helper
// procs but inside the DATAFLOW region break SPSC on sv[]. HLS adds FIFOs
// and serializes. Plan's code structure has the same flaw. Fix would
// require factoring those into a Process C.
#ifndef TN4AD_B23_INTERNAL_DATAFLOW_5Q
#define TN4AD_B23_INTERNAL_DATAFLOW_5Q 0
#endif
#ifndef TN4AD_B7_5
#define TN4AD_B7_5 1           // Step 5: acc_t internal accumulators, qae_t at boundaries
#endif

#if TN4AD_B7_5
// Step 5: non-saturating wide-fractional internal type for hot arithmetic.
// 6 integer bits cover ±32 — products of values bounded by ~pi or ~1 never
// approach this. AP_TRN + AP_WRAP skip the rounding+saturation hardware that
// AP_RND + AP_SAT would otherwise insert after every intermediate multiply
// or add. Cast back to qae_t at storage boundaries (sv[i], out_lo/hi,
// out_exc) — that boundary cast still does AP_RND + AP_SAT, so external
// state retains the same precision contract.
//
// TN4AD_MUL_T_W is parameterised so you can trade WNS for precision the
// same way as TN4AD_QAE_W:
//   32 bit: precision ~1.5e-8, ~32-bit adders (was the original Batch 8 width)
//   28 bit: precision ~2.4e-7, ~28-bit adders, ~+0.2 ns WNS headroom
//   24 bit: precision ~3.8e-6, ~24-bit adders, ~+0.4 ns WNS headroom (default)
//   20 bit: precision ~6.1e-5, ~20-bit adders, ~+0.5 ns but risky for σ_min wires
#ifndef TN4AD_MUL_T_W
#define TN4AD_MUL_T_W 14
#endif
typedef ap_fixed<TN4AD_MUL_T_W, 6, AP_TRN, AP_WRAP> acc_t;
typedef acc_t mul_t;
#else
typedef qae_t mul_t;
#endif

// ===== Testbench Constants =====
#define CHECKPOINT_INTERVAL 100000
#define MAX_EVENTS 1000  // first-pass csim validation; set to -1 for unlimited

#endif // DEFINES_H
