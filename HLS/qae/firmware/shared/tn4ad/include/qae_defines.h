// cpp_inference/qae/include/qae_defines.h
// Architecture + normalization constants for QAE FAST — the production-grade
// FPGA-friendly QAE on the 1-4-4-5-5 jet-split partition.
//
// Source model: A6_depth1_rx_only_no_reupload (Phase 9 ablation winner).
// vs qae_jet_split (the previous A6 jet-split port at depth=2):
//   * DEPTH 1 (was 2)        — only one trainable layer per block
//   * NROT  1 (was 2)        — only RX trainable per wire (no RZ trainable)
//   * NO data re-upload      — data is encoded ONCE at the start; the depth
//                              loop only does (RX + entangler), no re-encode
//   * Same CRX/ring entangler with per-block trainable δ (the rare-tail knob)
//   * Same per-wire top-2 z-score head on the 9 trash measurements
//
// Result: ~95 gates per event (vs ~282 for qae_jet_split / qae_v6) — a ~3×
// reduction in gate count. Ato4l TPR@1e-5 = 7.19% (vs production's 5.62%),
// at the cost of −0.04 Ato4l AUC (0.861 vs 0.904) and +0.08 hChToTauNu AUC.

#ifndef QAE_DEFINES_H
#define QAE_DEFINES_H

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define QAE_INPUT_FEATURES 56
#define QAE_NUM_TRASH 9        // met1 + ele2 + mu2 + jet0_2 + jet1_2
#define QAE_DEPTH 1            // single trainable layer (was 2 for v6)
#define QAE_NROT  1            // only RX trainable per wire (was RX+RZ)
#define QAE_TOPK  2            // sum of top-2 positive per-wire z-scores
#define QAE_ENTANGLER_BASE_ANGLE (M_PI / 2.0)   // shared base; per-block δ added

// Physics normalization (raw physics value → gate angle), matches
// models/quantum_encoding.py norm_scheme="physics":
//   pt:  clip( log(max(pt,1e-6)+1) / PT_LOG_MAX, 0, 1 ) * pi   -> [0, pi]
//   eta: clip( eta / ETA_MAX, -1, 1 ) * pi                     -> [-pi, pi]
//   phi: clip( phi, -pi, pi )
#define QAE_PT_LOG_MAX 8.0
#define QAE_ETA_MAX 3.0

#endif
