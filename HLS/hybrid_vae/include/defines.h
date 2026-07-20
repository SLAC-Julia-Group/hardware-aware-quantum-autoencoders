// include/defines.h
//
// Architecture + fixed-point config for the deployed HYBRID_VAE 1-4-4-5-5
// CORRELATOR d=3 (Extended Variational AutoEncoder) tn4ad kernel.
//
// Source model: extended_quantum_vae jet_design="correlator" at depth=3.
// SW reference: /sdf/home/i/ivange/qvae/cpp_inference/hybrid_vae/  (vendored
// alongside as src/hybrid_vae_inference_ref.cpp + include/
// hybrid_vae_*.h for the in-process csim HW-vs-SW check).
//
// Per-block circuits (read hybrid_vae_inference_ref.cpp for the
// definitive gate sequence):
//   MET   (1q):   RY(pt) RZ(phi) → depth×{RX,RY,RZ trainable} →
//                 measure ⟨Z⟩, ⟨X⟩, ⟨Y⟩                              3 outs
//   ele   (4q):   per-wire RX(eta)/RY(pt)/RZ(phi) → CNOT chain →
//                 depth×{4×RX,4×RY trainable + CNOT chain} →
//                 measure 4⟨Z⟩+4⟨X⟩                                  8 outs
//   mu    (4q):   identical to ele with mu weights                     8 outs
//   jet0  (5q):   per-wire encode → CNOT chain →
//                 depth×{5×RX trainable + CNOT chain} →
//                 measure 5⟨Z⟩+⟨Z₃Z₄⟩+⟨X₃X₄⟩                          7 outs
//   jet1  (5q):   identical to jet0 with jet1 weights, no XX           6 outs
// Quantum encoder outputs = 3+8+8+7+6 = 32, fed to a 32→16 dense+ReLU →
// 16→3 z_mean MLP. Anomaly score = mean(z_mean²); trigger at FPR=1e-5
// threshold 1.262197e-2.
//
// IMPORTANT — trainable rotation weights are PRECOMPUTED COS/SIN PAIRS
// embedded as static const ROMs (hybrid_vae_weights.h). They are
// fed directly to apply_rx/apply_ry/apply_rz; the kernel does NOT call
// get_cs on them. The runtime physics-encoding angles (pt/eta/phi) still
// go through get_cs as before. The classical MLP weights/biases are also
// embedded as static const ROMs (hybrid_vae_classical.h).
//
// The weights_axi argument of tn4ad is RETAINED for ABI compatibility but
// is unused by the kernel (no AXI weights stream). Test.cc still passes
// a dummy weights1_data[] from include/weights.h.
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
// fractional bits resolve the HYBRID_VAE z-score scale.
#ifndef TN4AD_QAE_W
#define TN4AD_QAE_W 10
#endif
typedef ap_fixed<TN4AD_QAE_W, 3, AP_RND, AP_SAT> qae_t;

// Chained-multiply accumulator type used inside gate primitives so the
// AP_RND/AP_SAT rounding hardware isn't inserted between every intermediate
// step. Cast back to qae_t at storage boundaries.
//   18 bit, 6 integer bits, AP_TRN, AP_WRAP — products of qae_t values
//   bounded by ~pi never approach ±32, so wrap is safe; AP_TRN is the
//   cheapest rounding mode.
#ifndef TN4AD_MUL_T_W
#define TN4AD_MUL_T_W 18
#endif
typedef ap_fixed<TN4AD_MUL_T_W, 6, AP_TRN, AP_WRAP> mul_t;

// Dense-layer accumulator (weights in ~[-0.7, 0.7], sum of 32 products of
// qae_t * double weight → range ~[-22, 22]). 8 integer bits cover ±128;
// 12 fractional bits resolve the smallest hidden activations.
#ifndef TN4AD_MLP_W
#define TN4AD_MLP_W 20
#endif
typedef ap_fixed<TN4AD_MLP_W, 8, AP_RND, AP_SAT> mlp_t;

// Latent z values (dense_z_mean output: ~3 outputs from 16 hidden units).
// 4 integer bits cover ±8, comfortable headroom over observed |z|.
#ifndef TN4AD_Z_W
#define TN4AD_Z_W 18
#endif
typedef ap_fixed<TN4AD_Z_W, 4, AP_RND, AP_SAT> z_t;

// Anomaly score = mean(z²) in [0, ~16]; threshold is 1.262197e-2 so we
// need ~15 fractional bits to resolve it cleanly. 5 integer bits cover
// [0, 32].
#ifndef TN4AD_SCORE_W
#define TN4AD_SCORE_W 20
#endif
typedef ap_fixed<TN4AD_SCORE_W, 5, AP_RND, AP_SAT> score_t;

// Complex amplitude for statevector simulation
struct cx_t {
    qae_t re;
    qae_t im;
};

// ============================ HYBRID_VAE architecture ============================
// All concrete model parameters live in hybrid_vae_defines.h. The
// constants below are the names tn4ad and the kernel internals refer to.
#define HYBRID_VAE_DEPTH         3
#define HYBRID_VAE_ENCODER_DIM  32
#define HYBRID_VAE_HIDDEN_DIM   16
#define HYBRID_VAE_LATENT_DIM    3

// Per-block output counts (must sum to HYBRID_VAE_ENCODER_DIM = 32)
#define HYBRID_VAE_MET_OUT   3
#define HYBRID_VAE_ELE_OUT   8
#define HYBRID_VAE_MU_OUT    8
#define HYBRID_VAE_JET0_OUT  7
#define HYBRID_VAE_JET1_OUT  6

// Trigger threshold on the HYBRID_VAE anomaly score = mean(z²). Calibrated to
// FPR=1e-5 on the 2M-event background test (see hybrid_vae_stats.h).
#define HYBRID_VAE_TRIGGER_THRESHOLD score_t(1.262197e-2)

// ABI compatibility shim — tn4ad's weights_axi argument size. The kernel
// ignores it (real weights are embedded ROMs) but Test.cc / sources.tcl /
// the AXI bundle still need a non-zero-sized array. 4 is arbitrary.
#define QAE_WEIGHTS_TOTAL 4

// ============================ HLS knobs (legacy names) =====================
// Kept so the build/sweep scripts that reference these macros still work.
// Their semantics map onto the HYBRID_VAE kernel where meaningful:
//   T3=0 → top-level DATAFLOW on (5 quantum blocks run in parallel)
//   T4=1 → share the 4q lepton runner between ele and mu (one HLS instance)
//   B4_1=0 → DO NOT run-time dispatch ele/mu; let T4 wrappers handle it
//   B4_1_JET=0 → parallel jets (two 5q engines under DATAFLOW)
//   GET_CS_LIMIT=8 → ALLOCATION limit on the shared get_cs function
//   B22_INIT_*Q_TREE → init-product-state tree (no longer used by the
//                       trivial init_zero state, but kept for compile)
//   B25_UNROLL_CRX_5Q → irrelevant (CNOT, not CRX), kept for compile
#ifndef TN4AD_T3
#define TN4AD_T3 1
#endif
#ifndef TN4AD_T4
#define TN4AD_T4 1
#endif
#ifndef TN4AD_B4_1
#define TN4AD_B4_1 0
#endif
#ifndef TN4AD_B4_1_JET
#define TN4AD_B4_1_JET 0
#endif
#ifndef TN4AD_GET_CS_LIMIT
#define TN4AD_GET_CS_LIMIT 8
#endif
#ifndef TN4AD_MUL_LATENCY
#define TN4AD_MUL_LATENCY 2
#endif
#ifndef TN4AD_B22_INIT_4Q_TREE
#define TN4AD_B22_INIT_4Q_TREE 1
#endif
#ifndef TN4AD_B22_INIT_5Q_TREE
#define TN4AD_B22_INIT_5Q_TREE 1
#endif
#ifndef TN4AD_B25_UNROLL_CRX_5Q
#define TN4AD_B25_UNROLL_CRX_5Q 1
#endif

// ===== Testbench Constants =====
#define CHECKPOINT_INTERVAL 100000
#define MAX_EVENTS 1000  // first-pass csim validation; set to -1 for unlimited

#endif // DEFINES_H
