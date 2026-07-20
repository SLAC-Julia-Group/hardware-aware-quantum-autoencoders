#ifndef WEIGHTS_H
#define WEIGHTS_H
#include "defines.h"
// HYBRID_VAE port: real quantum and classical weights are embedded as static const
// ROMs inside QML_QAE.cc (via hybrid_vae_weights.h and
// hybrid_vae_classical.h). The AXI weights port on tn4ad is kept for
// ABI compatibility but is unused. This array satisfies Test.cc / sources.tcl.
const data_t weights1_data[QAE_WEIGHTS_TOTAL] = {0, 0, 0, 0};
#endif
