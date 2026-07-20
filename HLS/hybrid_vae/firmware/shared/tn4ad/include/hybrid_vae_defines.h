// cpp_inference/hybrid_vae/include/hybrid_vae_defines.h
// Architecture constants for HYBRID_VAE CORRELATOR-d3 — the FPGA-deployable 1-4-4-5-5
// Extended Quantum VAE that recovers the 1-4-4-10 baseline performance with
// only 23 extra quantum parameters (Ato4l AUC=0.927, TPR@1e-5=6.06%).
//
// Source model: extended_quantum_vae jet_design="correlator" at depth=3.
// vs the existing extended_vae port (1-4-4-10, depth=2):
//   * 5 sub-blocks instead of 4 — 10-qubit jet → 5-qubit jet0 + 5-qubit jet1
//   * DEPTH 3 (was 2) on every block
//   * Lepton ⟨X⟩ measurements unchanged (4 Z + 4 X each)
//   * Jet sub-block measurements REPLACE ⟨X⟩ with TWO-WIRE correlators:
//       jet0 → 5⟨Z⟩ + ⟨Z₃Z₄⟩ + ⟨X₃X₄⟩ = 7 outputs
//       jet1 → 5⟨Z⟩ + ⟨Z₃Z₄⟩         = 6 outputs
//   * Total quantum output stays 3 + 8 + 8 + 7 + 6 = 32 → classical MLP is
//     byte-identical to the baseline.

#ifndef HYBRID_VAE_DEFINES_H
#define HYBRID_VAE_DEFINES_H

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define HYBRID_VAE_INPUT_FEATURES 56
#define HYBRID_VAE_ENCODER_DIM    32
#define HYBRID_VAE_HIDDEN_DIM     16
#define HYBRID_VAE_LATENT_DIM      3

// Shared depth across every block (MET, ele, mu, jet0, jet1)
#define HYBRID_VAE_DEPTH 3

// Per-block trainable rotation counts per layer
//   MET   (1q): 3 trainable (RX, RY, RZ)
//   ele   (4q): 4 RX + 4 RY = 8 trainable
//   mu    (4q): 4 RX + 4 RY = 8 trainable
//   jet0  (5q): 5 RX only  = 5 trainable  (n_x=0 in the python factory)
//   jet1  (5q): 5 RX only  = 5 trainable
#define HYBRID_VAE_MET_PER_LAYER   3
#define HYBRID_VAE_ELE_PER_LAYER   8
#define HYBRID_VAE_MU_PER_LAYER    8
#define HYBRID_VAE_JET0_PER_LAYER  5
#define HYBRID_VAE_JET1_PER_LAYER  5

// Per-block output counts (must sum to 32)
#define HYBRID_VAE_MET_OUT   3
#define HYBRID_VAE_ELE_OUT   8
#define HYBRID_VAE_MU_OUT    8
#define HYBRID_VAE_JET0_OUT  7
#define HYBRID_VAE_JET1_OUT  6

// Inputs are EXPECTED TO BE PHYSICS-NORMALIZED already (radians), matching
// the existing extended_vae port convention:
//   pt:  clip(log(max(pt,1e-6)+1)/8, 0, 1) · π   -> [0, π]
//   eta: clip(eta/3, -1, 1) · π                  -> [-π, π]
//   phi: clip(phi, -π, π)
// (Pre-normalization is done host-side before calling the encoder.)

#endif
