// Auto-generated: qae (A6_depth1_rx_only_no_reupload, 1-4-4-5-5 partition).
// RX angles + per-wire scoring stats + 4 trainable entangler delta scalars,
// flat-packed for tn4ad. Layout documented in defines.h.
// Source: qvae/cpp_inference/qae/{qae_weights.h, qae_per_wire_stats.h}.
//
// vs the previous qae_jet_split layout (98 weights):
//   * DEPTH 1 (was 2)  -> MET_W: 1 (was 4), ELE_W/MU_W: 4 (was 16),
//                         JET0/JET1_W: 5 (was 20)
//   * NROT  1 (was 2)  -> only RX trainable per wire (no RZ)
//   * Same 9 wire stats + 4 deltas tail.
// Total: 41 weights (vs 98).
#ifndef WEIGHTS_H
#define WEIGHTS_H

#include "defines.h"

const data_t weights1_data[QAE_WEIGHTS_TOTAL] = {
    // [0]      MET_W (1,1,1)  -> single RX angle for MET wire
    1.008889271602061294e-02f,
    // [1..4]   ELE_W (1,4,1)
    -1.194760549733874022e+00f, -1.649776844812326781e-01f, -1.639898299542047510e-03f, -4.540153674685446297e-05f,
    // [5..8]   MU_W (1,4,1)
    -2.034928306942953569e-01f, -8.955925614939015678e-02f, -1.978974439182558040e-03f, -5.353781132566851270e-05f,
    // [9..13]  JET0_W (1,5,1)
    -4.714090799371721367e-03f, -6.021856256348898789e-02f, -9.660753304587163873e-03f, -1.937696515244683761e-03f,
    -5.740209781830091576e-04f,
    // [14..18] JET1_W (1,5,1)
    4.036150070854599761e-05f, -4.736396529296989515e-04f, -2.633358432849923036e-04f, -1.162291046463746698e-04f,
    -6.923421758989654841e-05f,
    // [19..27] WIRE_MU[9] (met, ele0, ele1, mu0, mu1, jet0_0, jet0_1, jet1_0, jet1_1)
    4.269625587935985678e-01f, 1.645927769783390884e-04f, 3.019412467498388110e-06f, 1.921381301571408796e-04f,
    7.139165088157143000e-06f, 5.539143984547112085e-03f, 2.166215490365955721e-03f, 1.151807759344517873e-04f,
    4.485841127070439878e-05f,
    // [28..36] WIRE_INV_SIGMA[9]
    9.780604437675798124e+00f, 1.941830040698386313e+02f, 1.058690860186770806e+04f, 2.926336692495665943e+02f,
    1.332463018576615923e+03f, 1.871685566794784350e+01f, 2.989018308035551641e+01f, 1.599257192763351441e+02f,
    2.790467110744221486e+02f,
    // [37]     DELTA_ELE   (trainable delta added to pi/2 for ele block's CRX entangler)
    -1.299053576206127714e+00f,
    // [38]     DELTA_MU
    -1.229214764344619182e+00f,
    // [39]     DELTA_JET0
    -1.416399551470798102e+00f,
    // [40]     DELTA_JET1
    -5.342344469489236358e-01f,
};

#endif
