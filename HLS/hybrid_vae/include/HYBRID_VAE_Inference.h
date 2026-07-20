// cpp_inference/hybrid_vae/include/HYBRID_VAE_Inference.h
// Public API for the 1-4-4-5-5 correlator-d3 HYBRID_VAE.

#ifndef HYBRID_VAE_INFERENCE_H
#define HYBRID_VAE_INFERENCE_H

#include <array>

#include "hybrid_vae_defines.h"

// Quantum encoder only (56 physics-normalized features → 32 expectation values).
std::array<double, HYBRID_VAE_ENCODER_DIM>
hybrid_vae_encoder(const double x[HYBRID_VAE_INPUT_FEATURES]);

// Full anomaly pipeline (56 → scalar CKL score = mean(z_mean²)).
double hybrid_vae_anomaly_score(
    const double x[HYBRID_VAE_INPUT_FEATURES]);

// Latent z_mean (56 → 3-D Gaussian latent mean).
std::array<double, HYBRID_VAE_LATENT_DIM>
hybrid_vae_z_mean(const double x[HYBRID_VAE_INPUT_FEATURES]);

// Binary trigger: score ≥ HYBRID_VAE_TRIGGER_THRESHOLD baked in by
// the exporter (FPR=1e-5 working point on 2M bg-test).
bool hybrid_vae_trigger(
    const double x[HYBRID_VAE_INPUT_FEATURES]);

// Explicit-threshold trigger for working-point flexibility.
bool hybrid_vae_trigger_at(
    const double x[HYBRID_VAE_INPUT_FEATURES], double threshold);

#endif
