// cpp_inference/hybrid_vae/src/hybrid_vae_inference_ref.cpp
// Reference kernel for the 1-4-4-5-5 correlator-d3 HYBRID_VAE.
//
// Per-block circuit pattern:
//   MET (1q):
//       RY(pt) RZ(phi)                                     (initial encode)
//       repeat DEPTH:  RX(w) RY(w) RZ(w)                    (trainable)
//       measure ⟨Z⟩, ⟨X⟩, ⟨Y⟩
//   ele / mu (4q):
//       RX(eta_k) RY(pt_k) RZ(phi_k) per wire k             (initial encode)
//       CNOT(0,1) CNOT(1,2) CNOT(2,3)                       (initial chain)
//       repeat DEPTH:
//           4× RX(w_k) per wire ; 4× RY(w_k) per wire        (trainable)
//           CNOT(0,1) CNOT(1,2) CNOT(2,3)
//       measure 4× ⟨Z⟩ + 4× ⟨X⟩  (8 outputs)
//   jet0 / jet1 (5q):
//       RX(eta_k) RY(pt_k) RZ(phi_k) per wire k              (initial encode)
//       CNOT(0,1)..CNOT(3,4)                                 (initial chain)
//       repeat DEPTH:
//           5× RX(w_k) per wire                              (trainable, NO RY)
//           CNOT(0,1)..CNOT(3,4)
//       measure 5× ⟨Z⟩ + ⟨Z₃Z₄⟩  [+ ⟨X₃X₄⟩ for jet0]
//
// Outputs are concatenated as [met(3), ele(8), mu(8), jet0(7), jet1(6)] = 32.
//
// The classical MLP (32→16→3) is byte-identical to the 1-4-4-10 baseline
// extended_vae port. Anomaly score = mean(z_mean²) (CKL).
//
// Generated headers (built by scripts/export_hybrid_vae_weights.py):
//   ../generated/hybrid_vae_weights.h    (quantum precomputed cos/sin pairs)
//   ../generated/hybrid_vae_classical.h  (dense + z_mean weights/biases)
//   ../generated/hybrid_vae_stats.h      (trigger thresholds)

#include <algorithm>
#include <array>
#include <cmath>

#include "hybrid_vae_defines.h"
#include "HYBRID_VAE_Inference.h"

#include "hybrid_vae_weights.h"
#include "hybrid_vae_classical.h"
#include "hybrid_vae_stats.h"

// ==========================================================================
// Complex + Statevector  (same as extended_vae port — bit-exact validated)
// ==========================================================================

struct Cx {
    double re;
    double im;
};
inline Cx cx_add(const Cx& a, const Cx& b) { return {a.re + b.re, a.im + b.im}; }
inline Cx cx_sub(const Cx& a, const Cx& b) { return {a.re - b.re, a.im - b.im}; }
inline Cx cx_mul_real(const Cx& a, double x) { return {a.re * x, a.im * x}; }
inline Cx cx_mul_minus_i(const Cx& a, double s) { return {s * a.im, -s * a.re}; }
inline Cx cx_mul_phase_pos(const Cx& a, double c, double s) {
    return {a.re * c - a.im * s, a.re * s + a.im * c};
}
inline Cx cx_mul_phase_neg(const Cx& a, double c, double s) {
    return {a.re * c + a.im * s, -a.re * s + a.im * c};
}

template <int NQ>
struct StateVec {
    static constexpr int DIM = 1 << NQ;
    std::array<Cx, DIM> a{};
    void init_zero() {
        for (int i = 0; i < DIM; ++i) a[i] = {0.0, 0.0};
        a[0] = {1.0, 0.0};
    }
};

inline void get_cs(double theta, double& c, double& s) {
    double half = theta / 2.0;
    c = std::cos(half);
    s = std::sin(half);
}

// ==========================================================================
// Single-qubit gates  (same as extended_vae port)
// ==========================================================================

template <int NQ>
void apply_rx(StateVec<NQ>& sv, int wire, double c, double s) {
    const int stride = 1 << wire;
    constexpr int DIM = StateVec<NQ>::DIM;
    for (int base = 0; base < DIM; base += (stride << 1)) {
        for (int j = 0; j < stride; ++j) {
            int i0 = base + j, i1 = i0 + stride;
            Cx a = sv.a[i0], b = sv.a[i1];
            sv.a[i0] = cx_add(cx_mul_real(a, c), cx_mul_minus_i(b, s));
            sv.a[i1] = cx_add(cx_mul_minus_i(a, s), cx_mul_real(b, c));
        }
    }
}

template <int NQ>
void apply_ry(StateVec<NQ>& sv, int wire, double c, double s) {
    const int stride = 1 << wire;
    constexpr int DIM = StateVec<NQ>::DIM;
    for (int base = 0; base < DIM; base += (stride << 1)) {
        for (int j = 0; j < stride; ++j) {
            int i0 = base + j, i1 = i0 + stride;
            Cx a = sv.a[i0], b = sv.a[i1];
            sv.a[i0] = cx_sub(cx_mul_real(a, c), cx_mul_real(b, s));
            sv.a[i1] = cx_add(cx_mul_real(a, s), cx_mul_real(b, c));
        }
    }
}

template <int NQ>
void apply_rz(StateVec<NQ>& sv, int wire, double c, double s) {
    constexpr int DIM = StateVec<NQ>::DIM;
    const int bit = 1 << wire;
    for (int i = 0; i < DIM; ++i) {
        if ((i & bit) == 0)  sv.a[i] = cx_mul_phase_neg(sv.a[i], c, s);
        else                 sv.a[i] = cx_mul_phase_pos(sv.a[i], c, s);
    }
}

template <int NQ>
void apply_cnot(StateVec<NQ>& sv, int control, int target) {
    constexpr int DIM = StateVec<NQ>::DIM;
    const int cb = 1 << control, tb = 1 << target;
    for (int i = 0; i < DIM; ++i) {
        if ((i & cb) && ((i & tb) == 0)) {
            int j = i | tb;
            std::swap(sv.a[i], sv.a[j]);
        }
    }
}

// ==========================================================================
// Measurements
// ==========================================================================

template <int NQ>
double measure_expZ(const StateVec<NQ>& sv, int wire) {
    constexpr int DIM = StateVec<NQ>::DIM;
    const int bit = 1 << wire;
    double acc = 0.0;
    for (int i = 0; i < DIM; ++i) {
        double p = sv.a[i].re * sv.a[i].re + sv.a[i].im * sv.a[i].im;
        acc += ((i & bit) ? -p : +p);
    }
    return acc;
}

template <int NQ>
double measure_expX(const StateVec<NQ>& sv, int wire) {
    constexpr int DIM = StateVec<NQ>::DIM;
    const int stride = 1 << wire;
    double acc = 0.0;
    for (int base = 0; base < DIM; base += (stride << 1)) {
        for (int j = 0; j < stride; ++j) {
            int i0 = base + j, i1 = i0 + stride;
            // ⟨X_k⟩ = 2 Re(a[i0]^* · a[i1])
            acc += 2.0 * (sv.a[i0].re * sv.a[i1].re +
                          sv.a[i0].im * sv.a[i1].im);
        }
    }
    return acc;
}

template <int NQ>
double measure_expY(const StateVec<NQ>& sv, int wire) {
    constexpr int DIM = StateVec<NQ>::DIM;
    const int stride = 1 << wire;
    double acc = 0.0;
    for (int base = 0; base < DIM; base += (stride << 1)) {
        for (int j = 0; j < stride; ++j) {
            int i0 = base + j, i1 = i0 + stride;
            // ⟨Y_k⟩ = 2 Im(a[i0]^* · a[i1])
            acc += 2.0 * (sv.a[i0].re * sv.a[i1].im -
                          sv.a[i0].im * sv.a[i1].re);
        }
    }
    return acc;
}

// Two-wire ⟨Z_a Z_b⟩ correlator. Diagonal in the computational basis: each
// amplitude contributes |a[i]|² · sign, where sign = +1 if bits a,b agree
// (both 0 or both 1) and -1 otherwise.
template <int NQ>
double measure_expZZ(const StateVec<NQ>& sv, int wire_a, int wire_b) {
    constexpr int DIM = StateVec<NQ>::DIM;
    const int bit_a = 1 << wire_a;
    const int bit_b = 1 << wire_b;
    double acc = 0.0;
    for (int i = 0; i < DIM; ++i) {
        double p = sv.a[i].re * sv.a[i].re + sv.a[i].im * sv.a[i].im;
        bool a_set = (i & bit_a) != 0;
        bool b_set = (i & bit_b) != 0;
        acc += (a_set == b_set) ? +p : -p;
    }
    return acc;
}

// Two-wire ⟨X_a X_b⟩ correlator. Flips both bits → couples each amplitude
// |i⟩ to |i ⊕ bit_a ⊕ bit_b⟩. Sum unique pairs to avoid double counting.
template <int NQ>
double measure_expXX(const StateVec<NQ>& sv, int wire_a, int wire_b) {
    constexpr int DIM = StateVec<NQ>::DIM;
    const int flip_mask = (1 << wire_a) | (1 << wire_b);
    double acc = 0.0;
    for (int i = 0; i < DIM; ++i) {
        int j = i ^ flip_mask;
        if (i < j) {
            // ⟨X_a X_b⟩ contribution from this pair = 2 Re(a[i]^* · a[j])
            acc += 2.0 * (sv.a[i].re * sv.a[j].re +
                          sv.a[i].im * sv.a[j].im);
        }
    }
    return acc;
}

// ==========================================================================
// Block circuits
// ==========================================================================

// MET (1q): 3 outputs — ⟨Z⟩, ⟨X⟩, ⟨Y⟩
// Initial: RY(pt) RZ(phi)
// Trainable per layer: RX(w[d*3]) RY(w[d*3+1]) RZ(w[d*3+2])
std::array<double, HYBRID_VAE_MET_OUT>
run_met_block(double pt, double phi) {
    StateVec<1> sv;
    sv.init_zero();
    double c, s;
    get_cs(pt,  c, s); apply_ry(sv, 0, c, s);
    get_cs(phi, c, s); apply_rz(sv, 0, c, s);
    for (int d = 0; d < HYBRID_VAE_DEPTH; ++d) {
        int base = d * HYBRID_VAE_MET_PER_LAYER;
        apply_rx(sv, 0, HYBRID_VAE_MET_W_C[base + 0],
                        HYBRID_VAE_MET_W_S[base + 0]);
        apply_ry(sv, 0, HYBRID_VAE_MET_W_C[base + 1],
                        HYBRID_VAE_MET_W_S[base + 1]);
        apply_rz(sv, 0, HYBRID_VAE_MET_W_C[base + 2],
                        HYBRID_VAE_MET_W_S[base + 2]);
    }
    return {measure_expZ(sv, 0), measure_expX(sv, 0), measure_expY(sv, 0)};
}

// Lepton block (4q): 8 outputs — 4× ⟨Z⟩, 4× ⟨X⟩
// Per layer: 4 RX (one per wire) + 4 RY (one per wire) + CNOT chain.
// `w_c, w_s`  are the precomputed cos/sin arrays for that block's weights.
template <int Depth>
std::array<double, 8> run_lepton4_block(
    const double pt[4], const double eta[4], const double phi[4],
    const double* w_c, const double* w_s)
{
    StateVec<4> sv;
    sv.init_zero();
    double c, s;
    for (int k = 0; k < 4; ++k) {
        get_cs(eta[k], c, s); apply_rx(sv, k, c, s);
        get_cs(pt[k],  c, s); apply_ry(sv, k, c, s);
        get_cs(phi[k], c, s); apply_rz(sv, k, c, s);
    }
    for (int k = 0; k < 3; ++k) apply_cnot(sv, k, k + 1);
    for (int d = 0; d < Depth; ++d) {
        int base = d * HYBRID_VAE_ELE_PER_LAYER;   // 8 / layer
        for (int k = 0; k < 4; ++k) {
            apply_rx(sv, k, w_c[base + k],     w_s[base + k]);
            apply_ry(sv, k, w_c[base + 4 + k], w_s[base + 4 + k]);
        }
        for (int k = 0; k < 3; ++k) apply_cnot(sv, k, k + 1);
    }
    std::array<double, 8> out;
    for (int k = 0; k < 4; ++k) out[k]     = measure_expZ(sv, k);
    for (int k = 0; k < 4; ++k) out[4 + k] = measure_expX(sv, k);
    return out;
}

// Jet sub-block (5q): outputs = 5× ⟨Z⟩ + ⟨Z₃Z₄⟩ + [optionally ⟨X₃X₄⟩]
// Per layer: 5 RX (one per wire) only (no RY trainable since n_x=0 in the
// python factory) + CNOT chain.
template <int Depth>
void run_jet5_circuit(StateVec<5>& sv,
                      const double pt[5], const double eta[5], const double phi[5],
                      const double* w_c, const double* w_s)
{
    sv.init_zero();
    double c, s;
    for (int k = 0; k < 5; ++k) {
        get_cs(eta[k], c, s); apply_rx(sv, k, c, s);
        get_cs(pt[k],  c, s); apply_ry(sv, k, c, s);
        get_cs(phi[k], c, s); apply_rz(sv, k, c, s);
    }
    for (int k = 0; k < 4; ++k) apply_cnot(sv, k, k + 1);
    for (int d = 0; d < Depth; ++d) {
        int base = d * HYBRID_VAE_JET0_PER_LAYER;   // 5 / layer
        for (int k = 0; k < 5; ++k) {
            apply_rx(sv, k, w_c[base + k], w_s[base + k]);
        }
        for (int k = 0; k < 4; ++k) apply_cnot(sv, k, k + 1);
    }
}

// jet0 — 7 outputs (5⟨Z⟩ + ⟨Z₃Z₄⟩ + ⟨X₃X₄⟩)
std::array<double, HYBRID_VAE_JET0_OUT>
run_jet0_block(const double pt[5], const double eta[5], const double phi[5]) {
    StateVec<5> sv;
    run_jet5_circuit<HYBRID_VAE_DEPTH>(
        sv, pt, eta, phi,
        HYBRID_VAE_JET0_W_C, HYBRID_VAE_JET0_W_S);
    std::array<double, HYBRID_VAE_JET0_OUT> out;
    for (int k = 0; k < 5; ++k) out[k] = measure_expZ(sv, k);
    out[5] = measure_expZZ(sv, 3, 4);
    out[6] = measure_expXX(sv, 3, 4);
    return out;
}

// jet1 — 6 outputs (5⟨Z⟩ + ⟨Z₃Z₄⟩)  (no ⟨X₃X₄⟩)
std::array<double, HYBRID_VAE_JET1_OUT>
run_jet1_block(const double pt[5], const double eta[5], const double phi[5]) {
    StateVec<5> sv;
    run_jet5_circuit<HYBRID_VAE_DEPTH>(
        sv, pt, eta, phi,
        HYBRID_VAE_JET1_W_C, HYBRID_VAE_JET1_W_S);
    std::array<double, HYBRID_VAE_JET1_OUT> out;
    for (int k = 0; k < 5; ++k) out[k] = measure_expZ(sv, k);
    out[5] = measure_expZZ(sv, 3, 4);
    return out;
}

// ==========================================================================
// Quantum encoder  (56 physics-normalized features → 32 expectation values)
// ==========================================================================
//
// Feature layout (same as extended_vae port and all QAE ports):
//   [0]      MET pt
//   [1]      MET phi
//   [2..5]   ele pt   (4)
//   [6..9]   ele eta  (4)
//   [10..13] ele phi  (4)
//   [14..17] mu pt    (4)
//   [18..21] mu eta   (4)
//   [22..25] mu phi   (4)
//   [26..35] jet pt   (10 jets)
//   [36..45] jet eta  (10 jets)
//   [46..55] jet phi  (10 jets)
//
// Jet partition (Fiedler ordering — identity for this dataset since jets are
// already pT-sorted):
//   jet0 = jets {0,1,2,3,4}
//   jet1 = jets {5,6,7,8,9}

std::array<double, HYBRID_VAE_ENCODER_DIM>
hybrid_vae_encoder(const double x[HYBRID_VAE_INPUT_FEATURES]) {
    std::array<double, HYBRID_VAE_ENCODER_DIM> out{};
    int o = 0;

    // MET: 3 outputs
    auto met_out = run_met_block(x[0], x[1]);
    for (int i = 0; i < HYBRID_VAE_MET_OUT; ++i) out[o++] = met_out[i];

    // Electrons: 8 outputs
    {
        double pt[4]  = {x[2],  x[3],  x[4],  x[5]};
        double eta[4] = {x[6],  x[7],  x[8],  x[9]};
        double phi[4] = {x[10], x[11], x[12], x[13]};
        auto ele_out = run_lepton4_block<HYBRID_VAE_DEPTH>(
            pt, eta, phi,
            HYBRID_VAE_ELE_W_C, HYBRID_VAE_ELE_W_S);
        for (int i = 0; i < HYBRID_VAE_ELE_OUT; ++i) out[o++] = ele_out[i];
    }

    // Muons: 8 outputs
    {
        double pt[4]  = {x[14], x[15], x[16], x[17]};
        double eta[4] = {x[18], x[19], x[20], x[21]};
        double phi[4] = {x[22], x[23], x[24], x[25]};
        auto mu_out = run_lepton4_block<HYBRID_VAE_DEPTH>(
            pt, eta, phi,
            HYBRID_VAE_MU_W_C, HYBRID_VAE_MU_W_S);
        for (int i = 0; i < HYBRID_VAE_MU_OUT; ++i) out[o++] = mu_out[i];
    }

    // jet0: jets 0..4, 7 outputs
    {
        double pt[5]  = {x[26], x[27], x[28], x[29], x[30]};
        double eta[5] = {x[36], x[37], x[38], x[39], x[40]};
        double phi[5] = {x[46], x[47], x[48], x[49], x[50]};
        auto jet0_out = run_jet0_block(pt, eta, phi);
        for (int i = 0; i < HYBRID_VAE_JET0_OUT; ++i) out[o++] = jet0_out[i];
    }

    // jet1: jets 5..9, 6 outputs
    {
        double pt[5]  = {x[31], x[32], x[33], x[34], x[35]};
        double eta[5] = {x[41], x[42], x[43], x[44], x[45]};
        double phi[5] = {x[51], x[52], x[53], x[54], x[55]};
        auto jet1_out = run_jet1_block(pt, eta, phi);
        for (int i = 0; i < HYBRID_VAE_JET1_OUT; ++i) out[o++] = jet1_out[i];
    }

    return out;   // o should now equal 32
}

// ==========================================================================
// Classical encoder MLP
// ==========================================================================
inline double relu(double x) { return x > 0.0 ? x : 0.0; }

static void dense_hidden_ref(const double q[HYBRID_VAE_ENCODER_DIM],
                             double hidden[HYBRID_VAE_HIDDEN_DIM]) {
    for (int i = 0; i < HYBRID_VAE_HIDDEN_DIM; ++i) {
        double sum = HYBRID_VAE_DENSE_HIDDEN_BIAS[i];
        for (int j = 0; j < HYBRID_VAE_ENCODER_DIM; ++j) {
            sum += HYBRID_VAE_DENSE_HIDDEN_WEIGHT[i][j] * q[j];
        }
        hidden[i] = relu(sum);
    }
}

static void z_mean_ref(const double hidden[HYBRID_VAE_HIDDEN_DIM],
                       double z[HYBRID_VAE_LATENT_DIM]) {
    for (int i = 0; i < HYBRID_VAE_LATENT_DIM; ++i) {
        double sum = HYBRID_VAE_Z_MEAN_BIAS[i];
        for (int j = 0; j < HYBRID_VAE_HIDDEN_DIM; ++j) {
            sum += HYBRID_VAE_Z_MEAN_WEIGHT[i][j] * hidden[j];
        }
        z[i] = sum;
    }
}

static double ckl_score(const double z[HYBRID_VAE_LATENT_DIM]) {
    double sum = 0.0;
    for (int i = 0; i < HYBRID_VAE_LATENT_DIM; ++i)
        sum += z[i] * z[i];
    return sum / HYBRID_VAE_LATENT_DIM;
}

// ==========================================================================
// Public API
// ==========================================================================

double hybrid_vae_anomaly_score(
    const double x[HYBRID_VAE_INPUT_FEATURES]) {
    auto q = hybrid_vae_encoder(x);
    double hidden[HYBRID_VAE_HIDDEN_DIM];
    dense_hidden_ref(q.data(), hidden);
    double z[HYBRID_VAE_LATENT_DIM];
    z_mean_ref(hidden, z);
    return ckl_score(z);
}

std::array<double, HYBRID_VAE_LATENT_DIM>
hybrid_vae_z_mean(const double x[HYBRID_VAE_INPUT_FEATURES]) {
    auto q = hybrid_vae_encoder(x);
    double hidden[HYBRID_VAE_HIDDEN_DIM];
    dense_hidden_ref(q.data(), hidden);
    std::array<double, HYBRID_VAE_LATENT_DIM> z;
    z_mean_ref(hidden, z.data());
    return z;
}

bool hybrid_vae_trigger(
    const double x[HYBRID_VAE_INPUT_FEATURES]) {
    return hybrid_vae_anomaly_score(x)
        >= HYBRID_VAE_TRIGGER_THRESHOLD;
}

bool hybrid_vae_trigger_at(
    const double x[HYBRID_VAE_INPUT_FEATURES], double threshold) {
    return hybrid_vae_anomaly_score(x) >= threshold;
}
