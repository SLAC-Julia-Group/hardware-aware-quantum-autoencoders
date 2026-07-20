// cpp_inference/qae/include/QAE_Inference.h
// Public API for the QAE FAST model:
//   - A6 encoder on 1-4-4-5-5, depth=1, RX-only trainable rotations,
//     CRX/ring + trainable entangler δ per multi-wire block.
//   - NO per-layer data re-upload — data is encoded once before the layer
//     loop. Saves ~half the rotation gates of qae_jet_split.
//   - Per-wire top-2 z-score head (identical math to qae_v4 / qae_jet_split).
//   - 23 trainable params total (1 MET + 4+1δ ele + 4+1δ mu + 5+1δ jet0 + 5+1δ jet1)
//
// Generated headers (from scripts/export_qae_weights.py):
//   generated/qae_weights.h         — RX angles + 4 trainable δ scalars
//   generated/qae_perwire_stats.h   — per-wire μ, 1/σ + trigger thresholds

#ifndef QAE_INFERENCE_H
#define QAE_INFERENCE_H

#include <array>

#include "qae_defines.h"

// Raw trash <Z> per wire — same 9-dim layout as qae_v4/qae_v6/qae_jet_split:
//   [met] [ele0 ele1] [mu0 mu1] [jet0_0 jet0_1] [jet1_0 jet1_1]   (9 total)
struct QAE_BlockOutputs {
    double met_z;
    std::array<double, 2> ele_z;
    std::array<double, 2> mu_z;
    std::array<double, 2> jet0_z;     // first 5-qubit jet block, trash wires {3, 4}
    std::array<double, 2> jet1_z;     // second 5-qubit jet block, trash wires {3, 4}
};

// Run all 5 block circuits on a raw unnormalized 56-feature input.
QAE_BlockOutputs qae_run_all_blocks(const double x[56]);

// Per-wire excitation p = (1 - <Z>)/2, packed in the 9-dim order above.
std::array<double, QAE_NUM_TRASH> qae_perwire_excitation(
    const QAE_BlockOutputs& o);

// Per-wire top-2 positive z-score sum (S6 head).
double qae_topk_z_score(
    const std::array<double, QAE_NUM_TRASH>& exc);

// End-to-end anomaly score (continuous).
double qae_anomaly_score_ref(const double x[56]);

// Binary trigger: score ≥ QAE_TRIGGER_THRESHOLD (FPR=1e-5 working point
// baked into qae_perwire_stats.h by the exporter).
bool qae_trigger(const double x[56]);

// Explicit-threshold trigger for working-point flexibility.
bool qae_trigger_at(const double x[56], double threshold);

#endif
