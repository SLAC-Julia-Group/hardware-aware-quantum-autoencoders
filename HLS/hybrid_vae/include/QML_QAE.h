// include/QML_QAE.h
#ifndef QML_QAE_H
#define QML_QAE_H

#include "defines.h"

// Top-level HLS entry function. The signature is preserved from the original
// scaffold for ABI compatibility (so the Vitis flow — sources.tcl, set_top
// tn4ad — and the IP-level AXI bundles keep working).
//   encoded_input_axi : 19 sites × (pt, eta, phi), PHYSICS-normalized angles
//   weights_axi       : UNUSED on the HYBRID_VAE port (real weights are embedded
//                       as static const ROMs inside QML_QAE.cc). Test.cc still
//                       passes a small dummy array (weights.h::weights1_data)
//                       so the AXI master port has a valid pointer.
//   norm_score        : HYBRID_VAE anomaly score = mean(z_mean²), float
//   trigger_decision  : norm_score > HYBRID_VAE_TRIGGER_THRESHOLD
void tn4ad(
    const data_t encoded_input_axi[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const data_t weights_axi[QAE_WEIGHTS_TOTAL],
    data_t* norm_score,
    bool* trigger_decision
);

#endif // QML_QAE_H
