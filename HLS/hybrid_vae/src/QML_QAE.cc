// src/QML_QAE.cc
//
// HYBRID_VAE 1-4-4-5-5 correlator d=3 — fixed-point HLS kernel.
//
// Architecture and gate sequence: see hybrid_vae_inference_ref.cpp.
// Per-block circuits in one sentence each:
//   MET  (1q): RY(pt)RZ(phi) initial → depth×{RX,RY,RZ trainable} →
//              measure ⟨Z⟩,⟨X⟩,⟨Y⟩.                                3 outputs
//   ele  (4q): 4×(RX(eta)RY(pt)RZ(phi)) → CNOT chain →
//              depth×{4×RX+4×RY trainable + CNOT chain} →
//              measure 4⟨Z⟩+4⟨X⟩.                                  8 outputs
//   mu   (4q): identical to ele with mu weights.                    8 outputs
//   jet0 (5q): 5×(RX(eta)RY(pt)RZ(phi)) → CNOT chain →
//              depth×{5×RX trainable + CNOT chain} →
//              measure 5⟨Z⟩+⟨Z₃Z₄⟩+⟨X₃X₄⟩.                         7 outputs
//   jet1 (5q): identical to jet0 with jet1 weights, no ⟨XX⟩.        6 outputs
// Concat → classical 32→16 dense+ReLU → 16→3 z_mean → score=mean(z²).
//
// Trainable rotation weights are PRECOMPUTED COS/SIN PAIRS embedded as
// static const ROMs (hybrid_vae_weights.h). They feed apply_rx/
// apply_ry/apply_rz directly — get_cs is NOT called on them. Only the
// runtime physics-encoding angles (pt/eta/phi) go through get_cs.

#include "defines.h"
#include "weights.h"
#include "QML_QAE.h"

#include "hybrid_vae_defines.h"
#include "hybrid_vae_weights.h"        // static const cos/sin arrays
#include "hybrid_vae_classical.h"      // dense + z_mean ROMs

#include <hls_math.h>

// =====================================================================
// Trig (runtime data-encoding gates only)
// =====================================================================
// get_cs is shared across every block via ALLOCATION limit=TN4AD_GET_CS_LIMIT
// in tn4ad — non-inline so the limit binds.
static void get_cs(qae_t theta, qae_t& c, qae_t& s) {
    #pragma HLS INLINE
    float half = 0.5f * (float)theta;
    c = qae_t(hls::cosf(half));
    s = qae_t(hls::sinf(half));
}

// =====================================================================
// 1-qubit gate primitives operating on sv[]-amplitude pairs (a, b).
// =====================================================================
// All three gates produce the standard fixed-point form. The accumulators
// stay in mul_t to drop AP_RND/AP_SAT between intermediate mul-add chains;
// the boundary cast back to qae_t happens when writing into sv[].

static inline void rx_pair(cx_t& a, cx_t& b, qae_t c, qae_t s) {
    #pragma HLS INLINE
    // RX(theta) = [[c, -i s], [-i s, c]]
    mul_t ap_re =  (mul_t)c * a.re + (mul_t)s * b.im;
    mul_t ap_im =  (mul_t)c * a.im - (mul_t)s * b.re;
    mul_t bp_re =  (mul_t)s * a.im + (mul_t)c * b.re;
    mul_t bp_im = -(mul_t)s * a.re + (mul_t)c * b.im;
    a.re = (qae_t)ap_re; a.im = (qae_t)ap_im;
    b.re = (qae_t)bp_re; b.im = (qae_t)bp_im;
}

static inline void ry_pair(cx_t& a, cx_t& b, qae_t c, qae_t s) {
    #pragma HLS INLINE
    // RY(theta) = [[c, -s], [s, c]]   (real)
    mul_t ap_re = (mul_t)c * a.re - (mul_t)s * b.re;
    mul_t ap_im = (mul_t)c * a.im - (mul_t)s * b.im;
    mul_t bp_re = (mul_t)s * a.re + (mul_t)c * b.re;
    mul_t bp_im = (mul_t)s * a.im + (mul_t)c * b.im;
    a.re = (qae_t)ap_re; a.im = (qae_t)ap_im;
    b.re = (qae_t)bp_re; b.im = (qae_t)bp_im;
}

// Phase versions of RZ — applied to amplitudes whose target bit is 0 or 1.
static inline void rz_phase_neg(cx_t& v, qae_t c, qae_t s) {
    #pragma HLS INLINE
    // |0⟩ branch: a * (c - i s)
    mul_t pr = (mul_t)c * v.re + (mul_t)s * v.im;
    mul_t pi_ = (mul_t)c * v.im - (mul_t)s * v.re;
    v.re = (qae_t)pr; v.im = (qae_t)pi_;
}
static inline void rz_phase_pos(cx_t& v, qae_t c, qae_t s) {
    #pragma HLS INLINE
    // |1⟩ branch: a * (c + i s)
    mul_t pr = (mul_t)c * v.re - (mul_t)s * v.im;
    mul_t pi_ = (mul_t)c * v.im + (mul_t)s * v.re;
    v.re = (qae_t)pr; v.im = (qae_t)pi_;
}

// =====================================================================
// apply_rx / apply_ry / apply_rz over a statevector of NQ qubits.
// Mirrors the SW reference exactly (same iteration order so floating
// quantization roundoff matches direction-wise).
// =====================================================================

template<int NQ, int WIRE>
static inline void apply_rx(cx_t sv[1 << NQ], qae_t c, qae_t s) {
    #pragma HLS INLINE
    constexpr int DIM    = 1 << NQ;
    constexpr int STRIDE = 1 << WIRE;
    for (int base = 0; base < DIM; base += (STRIDE << 1)) {
        #pragma HLS UNROLL
        for (int j = 0; j < STRIDE; ++j) {
            #pragma HLS UNROLL
            int i0 = base + j, i1 = i0 + STRIDE;
            rx_pair(sv[i0], sv[i1], c, s);
        }
    }
}

template<int NQ, int WIRE>
static inline void apply_ry(cx_t sv[1 << NQ], qae_t c, qae_t s) {
    #pragma HLS INLINE
    constexpr int DIM    = 1 << NQ;
    constexpr int STRIDE = 1 << WIRE;
    for (int base = 0; base < DIM; base += (STRIDE << 1)) {
        #pragma HLS UNROLL
        for (int j = 0; j < STRIDE; ++j) {
            #pragma HLS UNROLL
            int i0 = base + j, i1 = i0 + STRIDE;
            ry_pair(sv[i0], sv[i1], c, s);
        }
    }
}

template<int NQ, int WIRE>
static inline void apply_rz(cx_t sv[1 << NQ], qae_t c, qae_t s) {
    #pragma HLS INLINE
    constexpr int DIM = 1 << NQ;
    constexpr int BIT = 1 << WIRE;
    for (int i = 0; i < DIM; ++i) {
        #pragma HLS UNROLL
        if ((i & BIT) == 0) rz_phase_neg(sv[i], c, s);
        else                rz_phase_pos(sv[i], c, s);
    }
}

// =====================================================================
// CNOT — pure permutation, swap sv[i] and sv[i ^ (1<<target)] when the
// control bit is 1 and i < its swap-partner index (so each pair flips
// exactly once).
// =====================================================================
template<int NQ, int CONTROL, int TARGET>
static inline void apply_cnot(cx_t sv[1 << NQ]) {
    #pragma HLS INLINE
    constexpr int DIM = 1 << NQ;
    constexpr int CB  = 1 << CONTROL;
    constexpr int TB  = 1 << TARGET;
    for (int i = 0; i < DIM; ++i) {
        #pragma HLS UNROLL
        // Only act when control=1 and we're at the "low" side of the pair.
        if ((i & CB) && ((i & TB) == 0)) {
            int j = i | TB;
            cx_t tmp = sv[i];
            sv[i] = sv[j];
            sv[j] = tmp;
        }
    }
}

// =====================================================================
// State init |0..0⟩.
// =====================================================================
template<int NQ>
static inline void init_zero(cx_t sv[1 << NQ]) {
    #pragma HLS INLINE
    constexpr int DIM = 1 << NQ;
    INIT_ZERO: for (int i = 0; i < DIM; ++i) {
        #pragma HLS UNROLL
        sv[i].re = (qae_t)0;
        sv[i].im = (qae_t)0;
    }
    sv[0].re = (qae_t)1;
}

// =====================================================================
// Initial-encode gate fusion — operate on a 2-amplitude (alpha, beta)
// per wire instead of the full 2^NQ statevector. The state BEFORE the
// first CNOT chain is a product state, so each wire is independent and
// the per-wire RX/RY/RZ chain reduces to a 1q-state evolution. We then
// tensor-product the NQ wires into the full sv[2^NQ] in one II=1 pass.
//
// Saves the per-PIPELINE DSP-fill cost that was paid 3× per wire (once
// per gate) with the unfused path. Fused: 1 fill per wire (3 gates
// scheduled back-to-back inside the per-iteration body) + 1 fill for
// the tensor-product pass.
//
// Gate math mirrors the apply_rx/apply_ry/apply_rz semantics over
// (i0, i1) pairs — see hybrid_vae_inference_ref.cpp:85-120
// (cx_mul_real / cx_mul_minus_i / cx_mul_phase_neg/pos).
// =====================================================================

template<typename T>
static inline void apply_rx_1q_t(T& a_re, T& a_im, T& b_re, T& b_im,
                                 qae_t c, qae_t s) {
    #pragma HLS INLINE
    // RX(theta) = [[c, -i s], [-i s, c]]   (matches rx_pair / SW reference)
    T ap_re =  (T)c * a_re + (T)s * b_im;
    T ap_im =  (T)c * a_im - (T)s * b_re;
    T bp_re =  (T)s * a_im + (T)c * b_re;
    T bp_im = -(T)s * a_re + (T)c * b_im;
    a_re = ap_re; a_im = ap_im;
    b_re = bp_re; b_im = bp_im;
}

template<typename T>
static inline void apply_ry_1q_t(T& a_re, T& a_im, T& b_re, T& b_im,
                                 qae_t c, qae_t s) {
    #pragma HLS INLINE
    // RY(theta) = [[c, -s], [s, c]]   (real, matches ry_pair / SW reference)
    T ap_re = (T)c * a_re - (T)s * b_re;
    T ap_im = (T)c * a_im - (T)s * b_im;
    T bp_re = (T)s * a_re + (T)c * b_re;
    T bp_im = (T)s * a_im + (T)c * b_im;
    a_re = ap_re; a_im = ap_im;
    b_re = bp_re; b_im = bp_im;
}

template<typename T>
static inline void apply_rz_1q_t(T& a_re, T& a_im, T& b_re, T& b_im,
                                 qae_t c, qae_t s) {
    #pragma HLS INLINE
    // RZ neg branch (bit=0): a * (c - i s)  → matches rz_phase_neg
    // RZ pos branch (bit=1): b * (c + i s)  → matches rz_phase_pos
    T ap_re = (T)c * a_re + (T)s * a_im;
    T ap_im = (T)c * a_im - (T)s * a_re;
    T bp_re = (T)c * b_re - (T)s * b_im;
    T bp_im = (T)c * b_im + (T)s * b_re;
    a_re = ap_re; a_im = ap_im;
    b_re = bp_re; b_im = bp_im;
}

// Per-wire initial encode (RX(eta) RY(pt) RZ(phi)) operating on a
// 2-amplitude state — outputs alpha[k], beta[k] per wire. The single
// PIPELINE II=1 spans the whole 3-gate chain so the DSP-pipeline fill
// is paid once per wire (vs. once per gate in the unfused path).
template<int NQ>
static void hybrid_vae_initial_encode(
    const qae_t pt[NQ], const qae_t eta[NQ], const qae_t phi[NQ],
    cx_t alpha[NQ], cx_t beta[NQ])
{
    #pragma HLS INLINE
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    HYBRID_VAE_INIT_WIRES: for (int k = 0; k < NQ; ++k) {
        #pragma HLS PIPELINE II=1
        mul_t a_re = mul_t(1), a_im = mul_t(0);
        mul_t b_re = mul_t(0), b_im = mul_t(0);
        qae_t c, s;
        get_cs(eta[k], c, s); apply_rx_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
        get_cs(pt[k],  c, s); apply_ry_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
        get_cs(phi[k], c, s); apply_rz_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
        // Boundary cast: mul_t -> qae_t on assignment to cx_t members.
        alpha[k].re = a_re; alpha[k].im = a_im;
        beta[k].re  = b_re; beta[k].im  = b_im;
    }
}

// MET special case (1 wire, no eta — only RY(pt) RZ(phi))
static void hybrid_vae_met_initial_encode(qae_t pt, qae_t phi,
                                    cx_t& alpha_out, cx_t& beta_out) {
    #pragma HLS INLINE
    mul_t a_re = mul_t(1), a_im = mul_t(0);
    mul_t b_re = mul_t(0), b_im = mul_t(0);
    qae_t c, s;
    get_cs(pt,  c, s); apply_ry_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
    get_cs(phi, c, s); apply_rz_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
    alpha_out.re = a_re; alpha_out.im = a_im;
    beta_out.re  = b_re; beta_out.im  = b_im;
}

// Tensor-product initialisation: sv[i] = Π_k (alpha[k] or beta[k])
// depending on bit k of i. Single II=1 pass over the 2^NQ amplitudes.
// Accumulator stays in mul_t through the NQ-deep complex-mult chain to
// drop AP_RND/AP_SAT between intermediate steps — boundary cast happens
// when writing sv[i].
template<int NQ>
static void hybrid_vae_init_product_state(cx_t sv[1 << NQ],
                                    const cx_t alpha[NQ],
                                    const cx_t beta[NQ]) {
    #pragma HLS INLINE
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    #pragma HLS ARRAY_PARTITION variable=sv    complete
    constexpr int DIM = 1 << NQ;
    INIT_PRODUCT_OUTER: for (int i = 0; i < DIM; ++i) {
        #pragma HLS PIPELINE II=1
        mul_t acc_re = mul_t(1), acc_im = mul_t(0);
        INIT_PRODUCT_INNER: for (int k = 0; k < NQ; ++k) {
            #pragma HLS UNROLL
            cx_t f = (i & (1 << k)) ? beta[k] : alpha[k];
            mul_t re = acc_re * f.re - acc_im * f.im;
            mul_t im = acc_re * f.im + acc_im * f.re;
            acc_re = re;
            acc_im = im;
        }
        sv[i].re = acc_re;     // implicit cast mul_t -> qae_t at boundary
        sv[i].im = acc_im;
    }
}

// =====================================================================
// Measurements (return qae_t — caller stores into the 32-wide quantum
// output vector). Internal accumulators use mul_t to keep the long sums
// in non-saturating wide-fraction.
// =====================================================================

// ⟨Z_w⟩ = Σ |a[i]|² · (i&bit ? -1 : +1)
template<int NQ, int WIRE>
static inline qae_t measure_expZ(const cx_t sv[1 << NQ]) {
    #pragma HLS INLINE
    constexpr int DIM = 1 << NQ;
    constexpr int BIT = 1 << WIRE;
    mul_t acc = 0;
    MEAS_Z: for (int i = 0; i < DIM; ++i) {
        #pragma HLS PIPELINE II=1
        mul_t p = (mul_t)sv[i].re * sv[i].re + (mul_t)sv[i].im * sv[i].im;
        acc += (i & BIT) ? mul_t(-p) : p;
    }
    return (qae_t)acc;
}

// ⟨X_w⟩ = Σ_{base,j} 2 Re(a[i0]^* · a[i1])
template<int NQ, int WIRE>
static inline qae_t measure_expX(const cx_t sv[1 << NQ]) {
    #pragma HLS INLINE
    constexpr int DIM    = 1 << NQ;
    constexpr int STRIDE = 1 << WIRE;
    mul_t acc = 0;
    MEAS_X: for (int base = 0; base < DIM; base += (STRIDE << 1)) {
        #pragma HLS PIPELINE II=1
        for (int j = 0; j < STRIDE; ++j) {
            #pragma HLS UNROLL
            int i0 = base + j, i1 = i0 + STRIDE;
            mul_t t = (mul_t)sv[i0].re * sv[i1].re
                    + (mul_t)sv[i0].im * sv[i1].im;
            acc += (mul_t)(t + t);
        }
    }
    return (qae_t)acc;
}

// ⟨Y_w⟩ = Σ_{base,j} 2 Im(a[i0]^* · a[i1])
template<int NQ, int WIRE>
static inline qae_t measure_expY(const cx_t sv[1 << NQ]) {
    #pragma HLS INLINE
    constexpr int DIM    = 1 << NQ;
    constexpr int STRIDE = 1 << WIRE;
    mul_t acc = 0;
    MEAS_Y: for (int base = 0; base < DIM; base += (STRIDE << 1)) {
        #pragma HLS PIPELINE II=1
        for (int j = 0; j < STRIDE; ++j) {
            #pragma HLS UNROLL
            int i0 = base + j, i1 = i0 + STRIDE;
            mul_t t = (mul_t)sv[i0].re * sv[i1].im
                    - (mul_t)sv[i0].im * sv[i1].re;
            acc += (mul_t)(t + t);
        }
    }
    return (qae_t)acc;
}

// ⟨Z_a Z_b⟩ = Σ |a[i]|² · sign(bits a,b agree)
template<int NQ, int WIRE_A, int WIRE_B>
static inline qae_t measure_expZZ(const cx_t sv[1 << NQ]) {
    #pragma HLS INLINE
    constexpr int DIM   = 1 << NQ;
    constexpr int BIT_A = 1 << WIRE_A;
    constexpr int BIT_B = 1 << WIRE_B;
    mul_t acc = 0;
    MEAS_ZZ: for (int i = 0; i < DIM; ++i) {
        #pragma HLS PIPELINE II=1
        mul_t p = (mul_t)sv[i].re * sv[i].re + (mul_t)sv[i].im * sv[i].im;
        bool a_set = (i & BIT_A) != 0;
        bool b_set = (i & BIT_B) != 0;
        acc += (a_set == b_set) ? p : mul_t(-p);
    }
    return (qae_t)acc;
}

// ⟨X_a X_b⟩ — sum unique pairs of (i, i ^ flip_mask) so each pair counts once.
template<int NQ, int WIRE_A, int WIRE_B>
static inline qae_t measure_expXX(const cx_t sv[1 << NQ]) {
    #pragma HLS INLINE
    constexpr int DIM       = 1 << NQ;
    constexpr int FLIP_MASK = (1 << WIRE_A) | (1 << WIRE_B);
    mul_t acc = 0;
    MEAS_XX: for (int i = 0; i < DIM; ++i) {
        #pragma HLS PIPELINE II=1
        int j = i ^ FLIP_MASK;
        if (i < j) {
            mul_t t = (mul_t)sv[i].re * sv[j].re
                    + (mul_t)sv[i].im * sv[j].im;
            acc += (mul_t)(t + t);
        }
    }
    return (qae_t)acc;
}

// =====================================================================
// Per-block circuits
// =====================================================================
//
// Each block function is `static void X(...)` with `#pragma HLS INLINE off`
// so that, at the top level, HLS treats them as independent DATAFLOW
// processes that can run in parallel.

// MET (1q): 3 outputs — ⟨Z⟩, ⟨X⟩, ⟨Y⟩
// Initial: RY(pt) RZ(phi).  Trainable per layer: RX, RY, RZ from MET_W_*.
static void run_met_block(qae_t pt, qae_t phi, qae_t out[HYBRID_VAE_MET_OUT]) {
    #pragma HLS INLINE
    cx_t sv[2];
    #pragma HLS ARRAY_PARTITION variable=sv complete

    // Fused initial encode: RY(pt) RZ(phi) on a 2-amp state, then write
    // (alpha, beta) directly into sv[0..1]. Avoids 2 sv-wide PIPELINE
    // fills for the encode prologue. State after encode is a 1q product
    // state so this is exact.
    {
        cx_t alpha, beta;
        hybrid_vae_met_initial_encode(pt, phi, alpha, beta);
        sv[0] = alpha;
        sv[1] = beta;
    }

    MET_DEPTH: for (int d = 0; d < HYBRID_VAE_DEPTH; ++d) {
        #pragma HLS PIPELINE off
        int base = d * HYBRID_VAE_MET_PER_LAYER;
        apply_rx<1, 0>(sv,
                    qae_t(HYBRID_VAE_MET_W_C[base + 0]),
                    qae_t(HYBRID_VAE_MET_W_S[base + 0]));
        apply_ry<1, 0>(sv,
                    qae_t(HYBRID_VAE_MET_W_C[base + 1]),
                    qae_t(HYBRID_VAE_MET_W_S[base + 1]));
        apply_rz<1, 0>(sv,
                    qae_t(HYBRID_VAE_MET_W_C[base + 2]),
                    qae_t(HYBRID_VAE_MET_W_S[base + 2]));
    }

    out[0] = measure_expZ<1, 0>(sv);
    out[1] = measure_expX<1, 0>(sv);
    out[2] = measure_expY<1, 0>(sv);
}

// Lepton block (4q): 8 outputs — 4×⟨Z⟩ + 4×⟨X⟩
// Initial per wire: RX(eta) RY(pt) RZ(phi); then CNOT(0,1) CNOT(1,2) CNOT(2,3).
// Per layer: 4 RX + 4 RY trainable + CNOT chain.
//
// Templated on the weight-ROM pointers via raw `const double*` so the body
// can be shared between the ele and mu calls. The body itself is one
// instance — set TN4AD_T4=1 caps it via ALLOCATION below.
static void run_lepton4_block(
        qae_t pt0, qae_t pt1, qae_t pt2, qae_t pt3,
        qae_t eta0, qae_t eta1, qae_t eta2, qae_t eta3,
        qae_t phi0, qae_t phi1, qae_t phi2, qae_t phi3,
        const double* w_c, const double* w_s,
        qae_t out[8])
{
    #pragma HLS INLINE off
    cx_t sv[16];
    #pragma HLS ARRAY_PARTITION variable=sv complete

    qae_t pt[4]  = {pt0,  pt1,  pt2,  pt3};
    qae_t eta[4] = {eta0, eta1, eta2, eta3};
    qae_t phi[4] = {phi0, phi1, phi2, phi3};
    #pragma HLS ARRAY_PARTITION variable=pt  complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete

    // Fused initial encode: per-wire (RX(eta) RY(pt) RZ(phi)) reduces to
    // 1q evolution → (alpha_k, beta_k), then tensored into sv[16] in one
    // II=1 pass. State before the first CNOT is a product state so this
    // is algebraically exact.
    cx_t alpha[4], beta[4];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    hybrid_vae_initial_encode<4>(pt, eta, phi, alpha, beta);
    hybrid_vae_init_product_state<4>(sv, alpha, beta);

    // Initial CNOT chain — explicit.
    apply_cnot<4, 0, 1>(sv);
    apply_cnot<4, 1, 2>(sv);
    apply_cnot<4, 2, 3>(sv);

    LEP_DEPTH: for (int d = 0; d < HYBRID_VAE_DEPTH; ++d) {
        #pragma HLS PIPELINE off
        int base = d * HYBRID_VAE_ELE_PER_LAYER;
        apply_rx<4, 0>(sv, qae_t(w_c[base + 0]), qae_t(w_s[base + 0]));
        apply_rx<4, 1>(sv, qae_t(w_c[base + 1]), qae_t(w_s[base + 1]));
        apply_rx<4, 2>(sv, qae_t(w_c[base + 2]), qae_t(w_s[base + 2]));
        apply_rx<4, 3>(sv, qae_t(w_c[base + 3]), qae_t(w_s[base + 3]));
        apply_ry<4, 0>(sv, qae_t(w_c[base + 4]), qae_t(w_s[base + 4]));
        apply_ry<4, 1>(sv, qae_t(w_c[base + 5]), qae_t(w_s[base + 5]));
        apply_ry<4, 2>(sv, qae_t(w_c[base + 6]), qae_t(w_s[base + 6]));
        apply_ry<4, 3>(sv, qae_t(w_c[base + 7]), qae_t(w_s[base + 7]));
        apply_cnot<4, 0, 1>(sv);
        apply_cnot<4, 1, 2>(sv);
        apply_cnot<4, 2, 3>(sv);
    }

    out[0] = measure_expZ<4, 0>(sv);
    out[1] = measure_expZ<4, 1>(sv);
    out[2] = measure_expZ<4, 2>(sv);
    out[3] = measure_expZ<4, 3>(sv);
    out[4] = measure_expX<4, 0>(sv);
    out[5] = measure_expX<4, 1>(sv);
    out[6] = measure_expX<4, 2>(sv);
    out[7] = measure_expX<4, 3>(sv);
}

// Jet 5q core — runs the initial encode + CNOT chain + depth×{5RX + CNOT
// chain} on `sv`. Used by both jet0 and jet1; the trailing measurement
// pattern differs (jet0 has ⟨X₃X₄⟩, jet1 doesn't).
static inline void jet5_run_circuit(
        cx_t sv[32],
        const qae_t pt[5], const qae_t eta[5], const qae_t phi[5],
        const double* w_c, const double* w_s)
{
    #pragma HLS INLINE

    // Fused initial encode: per-wire (RX(eta) RY(pt) RZ(phi)) reduces to
    // 1q evolution → (alpha_k, beta_k), then tensored into sv[32] in one
    // II=1 pass. State before the first CNOT is a product state so this
    // is algebraically exact.
    cx_t alpha[5], beta[5];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    hybrid_vae_initial_encode<5>(pt, eta, phi, alpha, beta);
    hybrid_vae_init_product_state<5>(sv, alpha, beta);

    // Initial CNOT chain (0->1, 1->2, 2->3, 3->4) — explicit.
    apply_cnot<5, 0, 1>(sv);
    apply_cnot<5, 1, 2>(sv);
    apply_cnot<5, 2, 3>(sv);
    apply_cnot<5, 3, 4>(sv);

    JET5_DEPTH: for (int d = 0; d < HYBRID_VAE_DEPTH; ++d) {
        #pragma HLS PIPELINE off
        int base = d * HYBRID_VAE_JET0_PER_LAYER;   // 5 / layer
        apply_rx<5, 0>(sv, qae_t(w_c[base + 0]), qae_t(w_s[base + 0]));
        apply_rx<5, 1>(sv, qae_t(w_c[base + 1]), qae_t(w_s[base + 1]));
        apply_rx<5, 2>(sv, qae_t(w_c[base + 2]), qae_t(w_s[base + 2]));
        apply_rx<5, 3>(sv, qae_t(w_c[base + 3]), qae_t(w_s[base + 3]));
        apply_rx<5, 4>(sv, qae_t(w_c[base + 4]), qae_t(w_s[base + 4]));
        apply_cnot<5, 0, 1>(sv);
        apply_cnot<5, 1, 2>(sv);
        apply_cnot<5, 2, 3>(sv);
        apply_cnot<5, 3, 4>(sv);
    }
}

// Shared 5q jet engine — produces 5⟨Z⟩ + ⟨Z₃Z₄⟩ + ⟨X₃X₄⟩ (7 outputs).
// jet0 consumes all 7; jet1 discards out_z_xx[6] (the XX measurement).
// We always compute XX so HLS sees ONE physical engine for both callers
// (constrained via ALLOCATION limit=1 at the tn4ad top-level). Trading
// one extra measure_expXX per jet1 event for the LUT savings of sharing
// the 5q gate fabric (~86k LUT).
static void run_jet5_block(
        qae_t pt0, qae_t pt1, qae_t pt2, qae_t pt3, qae_t pt4,
        qae_t eta0, qae_t eta1, qae_t eta2, qae_t eta3, qae_t eta4,
        qae_t phi0, qae_t phi1, qae_t phi2, qae_t phi3, qae_t phi4,
        const double* w_c, const double* w_s,
        qae_t out_z_xx[7])
{
    #pragma HLS INLINE off
    cx_t sv[32];
    #pragma HLS ARRAY_PARTITION variable=sv complete

    qae_t pt[5]  = {pt0,  pt1,  pt2,  pt3,  pt4};
    qae_t eta[5] = {eta0, eta1, eta2, eta3, eta4};
    qae_t phi[5] = {phi0, phi1, phi2, phi3, phi4};
    #pragma HLS ARRAY_PARTITION variable=pt  complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete

    jet5_run_circuit(sv, pt, eta, phi, w_c, w_s);

    out_z_xx[0] = measure_expZ<5, 0>(sv);
    out_z_xx[1] = measure_expZ<5, 1>(sv);
    out_z_xx[2] = measure_expZ<5, 2>(sv);
    out_z_xx[3] = measure_expZ<5, 3>(sv);
    out_z_xx[4] = measure_expZ<5, 4>(sv);
    out_z_xx[5] = measure_expZZ<5, 3, 4>(sv);
    out_z_xx[6] = measure_expXX<5, 3, 4>(sv);
}

// =====================================================================
// Block dispatchers that pull the right slots out of the 19-site
// encoded-input buffer. One per block so each is its own DATAFLOW process.
// =====================================================================
//
// Site layout (Test.cc::load_input):
//   site 0    : MET   (pt, _, phi)        — encoded_input[0][1] unused
//   site 1..4 : ele 0..3                 (pt, eta, phi)
//   site 5..8 : mu  0..3                 (pt, eta, phi)
//   site 9..18: jet 0..9                 (pt, eta, phi)

static void run_met_from_encoded(
        const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
        qae_t out[HYBRID_VAE_MET_OUT])
{
    #pragma HLS INLINE
    run_met_block(encoded_input[0][0], encoded_input[0][2], out);
}

static void run_ele_from_encoded(
        const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
        qae_t out[HYBRID_VAE_ELE_OUT])
{
    #pragma HLS INLINE
    run_lepton4_block(
        encoded_input[1][0], encoded_input[2][0], encoded_input[3][0], encoded_input[4][0],
        encoded_input[1][1], encoded_input[2][1], encoded_input[3][1], encoded_input[4][1],
        encoded_input[1][2], encoded_input[2][2], encoded_input[3][2], encoded_input[4][2],
        HYBRID_VAE_ELE_W_C, HYBRID_VAE_ELE_W_S,
        out);
}

static void run_mu_from_encoded(
        const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
        qae_t out[HYBRID_VAE_MU_OUT])
{
    #pragma HLS INLINE
    run_lepton4_block(
        encoded_input[5][0], encoded_input[6][0], encoded_input[7][0], encoded_input[8][0],
        encoded_input[5][1], encoded_input[6][1], encoded_input[7][1], encoded_input[8][1],
        encoded_input[5][2], encoded_input[6][2], encoded_input[7][2], encoded_input[8][2],
        HYBRID_VAE_MU_W_C, HYBRID_VAE_MU_W_S,
        out);
}

static void run_jet0_from_encoded(
        const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
        qae_t out[HYBRID_VAE_JET0_OUT])
{
    #pragma HLS INLINE
    // jet0 → jets 0..4 (sites 9..13). Uses all 7 outputs from the shared
    // 5q engine (5⟨Z⟩ + ⟨Z₃Z₄⟩ + ⟨X₃X₄⟩).
    qae_t buf[7];
    #pragma HLS ARRAY_PARTITION variable=buf complete
    run_jet5_block(
        encoded_input[ 9][0], encoded_input[10][0], encoded_input[11][0], encoded_input[12][0], encoded_input[13][0],
        encoded_input[ 9][1], encoded_input[10][1], encoded_input[11][1], encoded_input[12][1], encoded_input[13][1],
        encoded_input[ 9][2], encoded_input[10][2], encoded_input[11][2], encoded_input[12][2], encoded_input[13][2],
        HYBRID_VAE_JET0_W_C, HYBRID_VAE_JET0_W_S,
        buf);
    for (int k = 0; k < HYBRID_VAE_JET0_OUT; ++k) {
        #pragma HLS UNROLL
        out[k] = buf[k];
    }
}

static void run_jet1_from_encoded(
        const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
        qae_t out[HYBRID_VAE_JET1_OUT])
{
    #pragma HLS INLINE
    // jet1 → jets 5..9 (sites 14..18). Shared 5q engine still emits 7
    // values; we discard buf[6] (⟨X₃X₄⟩) since jet1's measurement pattern
    // omits it.
    qae_t buf[7];
    #pragma HLS ARRAY_PARTITION variable=buf complete
    run_jet5_block(
        encoded_input[14][0], encoded_input[15][0], encoded_input[16][0], encoded_input[17][0], encoded_input[18][0],
        encoded_input[14][1], encoded_input[15][1], encoded_input[16][1], encoded_input[17][1], encoded_input[18][1],
        encoded_input[14][2], encoded_input[15][2], encoded_input[16][2], encoded_input[17][2], encoded_input[18][2],
        HYBRID_VAE_JET1_W_C, HYBRID_VAE_JET1_W_S,
        buf);
    for (int k = 0; k < HYBRID_VAE_JET1_OUT; ++k) {
        #pragma HLS UNROLL
        out[k] = buf[k];
    }
    // buf[6] = ⟨X₃X₄⟩ intentionally discarded — jet1 doesn't measure XX.
}

// =====================================================================
// Classical MLP head
// =====================================================================

// Concat the 5 per-block output vectors into one flat q[32].
static void concat_to_32(const qae_t met[HYBRID_VAE_MET_OUT],
                         const qae_t ele[HYBRID_VAE_ELE_OUT],
                         const qae_t mu[HYBRID_VAE_MU_OUT],
                         const qae_t jet0[HYBRID_VAE_JET0_OUT],
                         const qae_t jet1[HYBRID_VAE_JET1_OUT],
                         qae_t q[HYBRID_VAE_ENCODER_DIM]) {
    #pragma HLS INLINE
    // Use explicit per-region base offsets so the index arithmetic is purely
    // compile-time and HLS can fully unroll/flatten the copies.
    CAT_MET:  for (int k = 0; k < HYBRID_VAE_MET_OUT;  ++k) {
        #pragma HLS UNROLL
        q[k] = met[k];
    }
    CAT_ELE:  for (int k = 0; k < HYBRID_VAE_ELE_OUT;  ++k) {
        #pragma HLS UNROLL
        q[HYBRID_VAE_MET_OUT + k] = ele[k];
    }
    CAT_MU:   for (int k = 0; k < HYBRID_VAE_MU_OUT;   ++k) {
        #pragma HLS UNROLL
        q[HYBRID_VAE_MET_OUT + HYBRID_VAE_ELE_OUT + k] = mu[k];
    }
    CAT_JET0: for (int k = 0; k < HYBRID_VAE_JET0_OUT; ++k) {
        #pragma HLS UNROLL
        q[HYBRID_VAE_MET_OUT + HYBRID_VAE_ELE_OUT + HYBRID_VAE_MU_OUT + k] = jet0[k];
    }
    CAT_JET1: for (int k = 0; k < HYBRID_VAE_JET1_OUT; ++k) {
        #pragma HLS UNROLL
        q[HYBRID_VAE_MET_OUT + HYBRID_VAE_ELE_OUT + HYBRID_VAE_MU_OUT + HYBRID_VAE_JET0_OUT + k] = jet1[k];
    }
}

// 32 → 16 dense + ReLU. Weight/bias ROMs inferred from
// HYBRID_VAE_DENSE_HIDDEN_WEIGHT / _BIAS.
//
// LUT-saving variant: outer PIPELINE II=8 with the inner mac loop left
// rolled (no UNROLL). HLS time-multiplexes a small mul/add unit across
// the 32 inner iterations instead of laying down 32 parallel multipliers
// per output (was 16×32 = 512 fabric muls). MLP latency rises from ~38
// cyc to ~16×8 + chain ≈ 130 cyc, which is still well off the critical
// jet-bound II (~1288 cyc) so kernel II is unchanged. Math is identical
// (same accumulation order).
static void dense_hidden_32x16(const qae_t q[HYBRID_VAE_ENCODER_DIM],
                               qae_t hidden[HYBRID_VAE_HIDDEN_DIM]) {
    #pragma HLS INLINE
    #pragma HLS ARRAY_PARTITION variable=q      complete
    #pragma HLS ARRAY_PARTITION variable=hidden complete

    // Aggressive LUT-shave: force ONE mul/cycle by putting PIPELINE on the
    // inner accumulator loop instead of UNROLL-ing it. ~58k LUT → ~5-10k
    // for ~16 × 32 = 512 cyc (was 38). Big cycle cost but the MLP is well
    // off the critical path under DATAFLOW (jets dominate at 1288 cyc).
    // PIPELINE II=8 on the OUTER loop → HLS schedules 32 inner muls across
    // 8 cycles per output, giving 4-way parallel mul (32/8 = 4). 16 outputs
    // × 8 cyc/output + chain = ~140 cyc (vs 689 fully serialized).
    DENSE_HIDDEN_I: for (int i = 0; i < HYBRID_VAE_HIDDEN_DIM; ++i) {
        mlp_t acc = mlp_t(HYBRID_VAE_DENSE_HIDDEN_BIAS[i]);
        DENSE_HIDDEN_J: for (int j = 0; j < HYBRID_VAE_ENCODER_DIM; ++j) {
            #pragma HLS PIPELINE II=1
            acc += mlp_t(HYBRID_VAE_DENSE_HIDDEN_WEIGHT[i][j]) * mlp_t(q[j]);
        }
        // ReLU
        hidden[i] = (acc > mlp_t(0)) ? qae_t(acc) : qae_t(0);
    }
}

// 16 → 3 z_mean (no activation).
static void z_mean_16x3(const qae_t hidden[HYBRID_VAE_HIDDEN_DIM],
                        z_t z[HYBRID_VAE_LATENT_DIM]) {
    #pragma HLS INLINE
    #pragma HLS ARRAY_PARTITION variable=hidden complete
    #pragma HLS ARRAY_PARTITION variable=z      complete

    Z_MEAN_I: for (int i = 0; i < HYBRID_VAE_LATENT_DIM; ++i) {
        mlp_t acc = mlp_t(HYBRID_VAE_Z_MEAN_BIAS[i]);
        Z_MEAN_J: for (int j = 0; j < HYBRID_VAE_HIDDEN_DIM; ++j) {
            #pragma HLS PIPELINE II=1
            acc += mlp_t(HYBRID_VAE_Z_MEAN_WEIGHT[i][j]) * mlp_t(hidden[j]);
        }
        z[i] = z_t(acc);
    }
}

// score = (z0² + z1² + z2²) / 3
static score_t mean_z_squared(const z_t z[HYBRID_VAE_LATENT_DIM]) {
    #pragma HLS INLINE
    static const score_t INV_LATENT = score_t(1.0 / double(HYBRID_VAE_LATENT_DIM));
    mlp_t s2 = (mlp_t)z[0] * (mlp_t)z[0]
             + (mlp_t)z[1] * (mlp_t)z[1]
             + (mlp_t)z[2] * (mlp_t)z[2];
    return score_t(s2) * INV_LATENT;
}

// =====================================================================
// Input loader — copy AXI port into a local PIPO so the rest of the kernel
// reads from registers, not gmem.
// =====================================================================
static void load_input(
        const data_t encoded_input_axi[SMPO_INPUT_SITES][SMPO_PHYS_IN],
        qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN])
{
    #pragma HLS INLINE
    LOAD_INPUT_I: for (int i = 0; i < SMPO_INPUT_SITES; ++i) {
        LOAD_INPUT_J: for (int j = 0; j < SMPO_PHYS_IN; ++j) {
            #pragma HLS PIPELINE II=1
            encoded_input[i][j] = qae_t(encoded_input_axi[i][j]);
        }
    }
}

// =====================================================================
// Top-level kernel.
// =====================================================================
void tn4ad(
    const data_t encoded_input_axi[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const data_t weights_axi[QAE_WEIGHTS_TOTAL],   // unused — kept for ABI
    data_t* norm_score,
    bool* trigger_decision)
{
    #pragma HLS INTERFACE s_axilite port=return
    #pragma HLS INTERFACE m_axi port=encoded_input_axi offset=slave bundle=gmem0
    // weights_axi is unused (real weights are embedded static-const ROMs in
    // QML_QAE.cc). Use s_axilite instead of m_axi to drop the ~15k-LUT
    // gmem1 AXI master bundle. The 4-entry dummy still passes through but
    // no master hardware is instantiated.
    #pragma HLS INTERFACE s_axilite port=weights_axi
    #pragma HLS INTERFACE m_axi port=trigger_decision offset=slave bundle=gmem2
    #pragma HLS INTERFACE s_axilite port=norm_score
#if !TN4AD_T3
    #pragma HLS DATAFLOW
#endif
    #pragma HLS ALLOCATION function instances=get_cs limit=TN4AD_GET_CS_LIMIT
#if TN4AD_T4
    // Share the 4q lepton runner between ele and mu (one HLS instance).
    #pragma HLS ALLOCATION function instances=run_lepton4_block limit=1
#endif
    // DSP-shave: force jet0 and jet1 to share one physical run_jet5_block.
    #pragma HLS ALLOCATION function instances=run_jet5_block limit=1
    // Reverted: removed ALLOCATION limit=1 on run_jet5_block. The shrink
    // experiment showed it didn't actually save LUT (HLS was already
    // implicitly sharing the gate-template instantiations between jet0 and
    // jet1), and the explicit cap only changed bookkeeping while costing
    // ~5 cyc of inter-process serialization. Letting HLS schedule freely
    // returns to the 7.87 µs baseline.

    // Suppress "unused variable" warnings: weights_axi is part of the ABI
    // but is not consumed by the HYBRID_VAE kernel (real weights are embedded
    // static const ROMs).
    (void)weights_axi;

    // PIPO buffer for the encoded inputs.
    qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN];
    #pragma HLS ARRAY_PARTITION variable=encoded_input complete dim=1
    #pragma HLS ARRAY_PARTITION variable=encoded_input complete dim=2

    load_input(encoded_input_axi, encoded_input);

    // Five quantum block runs — under top-level DATAFLOW these execute as
    // parallel processes; otherwise serially.
    qae_t met_q [HYBRID_VAE_MET_OUT];
    qae_t ele_q [HYBRID_VAE_ELE_OUT];
    qae_t mu_q  [HYBRID_VAE_MU_OUT];
    qae_t jet0_q[HYBRID_VAE_JET0_OUT];
    qae_t jet1_q[HYBRID_VAE_JET1_OUT];
    #pragma HLS ARRAY_PARTITION variable=met_q  complete
    #pragma HLS ARRAY_PARTITION variable=ele_q  complete
    #pragma HLS ARRAY_PARTITION variable=mu_q   complete
    #pragma HLS ARRAY_PARTITION variable=jet0_q complete
    #pragma HLS ARRAY_PARTITION variable=jet1_q complete

    run_met_from_encoded (encoded_input, met_q);
    run_ele_from_encoded (encoded_input, ele_q);
    run_mu_from_encoded  (encoded_input, mu_q);
    run_jet0_from_encoded(encoded_input, jet0_q);
    run_jet1_from_encoded(encoded_input, jet1_q);

    // Concat to q[32] and run the classical MLP head.
    qae_t q_all[HYBRID_VAE_ENCODER_DIM];
    #pragma HLS ARRAY_PARTITION variable=q_all complete
    concat_to_32(met_q, ele_q, mu_q, jet0_q, jet1_q, q_all);

    qae_t hidden[HYBRID_VAE_HIDDEN_DIM];
    #pragma HLS ARRAY_PARTITION variable=hidden complete
    dense_hidden_32x16(q_all, hidden);

    z_t z[HYBRID_VAE_LATENT_DIM];
    #pragma HLS ARRAY_PARTITION variable=z complete
    z_mean_16x3(hidden, z);

    score_t score = mean_z_squared(z);

    *norm_score       = data_t(score);
    *trigger_decision = (score > HYBRID_VAE_TRIGGER_THRESHOLD);
}
