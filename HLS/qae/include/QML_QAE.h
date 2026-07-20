// include/QML_QAE.h
#ifndef QML_QAE_H
#define QML_QAE_H

#include "defines.h"

// Top-level HLS entry function (signature unchanged from the original scaffold
// so the Vitis flow — sources.tcl, set_top tn4ad — keeps working).
//   encoded_input_axi : 19 sites × (pt, eta, phi), PHYSICS-normalized angles
//   weights_axi       : qae_v6 RX/RZ angles + per-wire stats + 3 trainable δ
//                       scalars (see defines.h for the packing layout)
//   norm_score        : top-2 per-wire z-score anomaly score
//   trigger_decision  : norm_score > QAE_TRIGGER_THRESHOLD
void tn4ad(
    const data_t encoded_input_axi[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const data_t weights_axi[QAE_WEIGHTS_TOTAL],
    data_t* norm_score,
    bool* trigger_decision
);

#endif // QML_QAE_H
