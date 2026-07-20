// cpp_inference/qae/src/qae_inference_ref.cpp
// Reference kernel for QAE FAST — the smallest-and-fastest A6 variant.
//
// Per-block circuit (depth=1, NO data re-upload after the initial encode):
//   sv.init_zero()
//   encode                                          (initial data upload — ONLY once)
//   for d in 0..DEPTH-1:
//       for each wire k:  RX(w[d,k,0])              (NROT=1 trainable RX, no RZ)
//       if n_wires > 1:   CRX(π/2 + δ_block, k, (k+1) % n_wires) for k in 0..n-1
//   measure ⟨Z⟩ on the trash wires
//
// encode = RX(eta) RY(pt) RZ(phi) per wire   (RY(pt) RZ(phi) only for MET).
//
// Generated headers (built by scripts/export_qae_weights.py):
//   ../generated/qae_weights.h          (RX angles + 4 δ scalars)
//   ../generated/qae_perwire_stats.h    (per-wire μ, 1/σ, trigger thresholds)

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "qae_defines.h"
#include "QAE_Inference.h"

#include "qae_weights.h"
#include "qae_perwire_stats.h"

// ---------------------------------------------------------------------------
// Physics normalization (raw physics value → gate angle).
// ---------------------------------------------------------------------------
inline double fast_norm_pt(double pt) {
    double lg = std::log(std::max(pt, 1e-6) + 1.0) / QAE_PT_LOG_MAX;
    lg = std::min(std::max(lg, 0.0), 1.0);
    return lg * M_PI;
}
inline double fast_norm_eta(double eta) {
    double s = eta / QAE_ETA_MAX;
    s = std::min(std::max(s, -1.0), 1.0);
    return s * M_PI;
}
inline double fast_norm_phi(double phi) {
    return std::min(std::max(phi, -M_PI), M_PI);
}

// ---------------------------------------------------------------------------
// Statevector + gates (same conventions as qae_v4/v6/jet_split — bit-exact
// validated to ~3e-12 across the older ports).
// ---------------------------------------------------------------------------
struct Cx { double re, im; };
inline Cx cx_add(const Cx& a, const Cx& b) { return {a.re + b.re, a.im + b.im}; }
inline Cx cx_sub(const Cx& a, const Cx& b) { return {a.re - b.re, a.im - b.im}; }
inline Cx cx_mul_real(const Cx& a, double x) { return {a.re * x, a.im * x}; }
inline Cx cx_mul_minus_i(const Cx& a, double s) { return {s * a.im, -s * a.re}; }
inline Cx cx_phase_pos(const Cx& a, double c, double s) {
    return {a.re * c - a.im * s, a.re * s + a.im * c};
}
inline Cx cx_phase_neg(const Cx& a, double c, double s) {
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
        if ((i & bit) == 0) sv.a[i] = cx_phase_neg(sv.a[i], c, s);
        else                sv.a[i] = cx_phase_pos(sv.a[i], c, s);
    }
}

template <int NQ>
void apply_crx(StateVec<NQ>& sv, int control, int target, double c, double s) {
    if (control == target) throw std::runtime_error("CRX control == target");
    constexpr int DIM = StateVec<NQ>::DIM;
    const int cb = 1 << control, tb = 1 << target;
    for (int i = 0; i < DIM; ++i) {
        if ((i & cb) && !(i & tb)) {
            int j = i | tb;
            Cx a = sv.a[i], b = sv.a[j];
            sv.a[i] = cx_add(cx_mul_real(a, c), cx_mul_minus_i(b, s));
            sv.a[j] = cx_add(cx_mul_minus_i(a, s), cx_mul_real(b, c));
        }
    }
}

template <int NQ>
double measure_expZ(const StateVec<NQ>& sv, int wire) {
    constexpr int DIM = StateVec<NQ>::DIM;
    const int bit = 1 << wire;
    double acc = 0.0;
    for (int i = 0; i < DIM; ++i) {
        const Cx& z = sv.a[i];
        double p = z.re * z.re + z.im * z.im;
        acc += ((i & bit) ? -p : +p);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Feature indices (same 56-feature layout as the rest of the ports).
// ---------------------------------------------------------------------------
struct PIdx { int pt, eta, phi; };
static const PIdx MET_P[1]   = {{0, -1, 1}};
static const PIdx ELE_P[4]   = {{2,6,10},{3,7,11},{4,8,12},{5,9,13}};
static const PIdx MU_P[4]    = {{14,18,22},{15,19,23},{16,20,24},{17,21,25}};
static const PIdx JET0_P[5]  = {{26,36,46},{27,37,47},{28,38,48},
                                {29,39,49},{30,40,50}};
static const PIdx JET1_P[5]  = {{31,41,51},{32,42,52},{33,43,53},
                                {34,44,54},{35,45,55}};

// Apply the initial data encoding RX(eta) RY(pt) RZ(phi) per wire.
// MET skips the RX(eta) since it has no eta feature.
template <int NQ>
void encode(StateVec<NQ>& sv, const double x[56], const PIdx* parts,
            int n_wires, bool has_eta) {
    double c, s;
    for (int k = 0; k < n_wires; ++k) {
        const PIdx& p = parts[k];
        if (has_eta) {
            get_cs(fast_norm_eta(x[p.eta]), c, s); apply_rx(sv, k, c, s);
        }
        get_cs(fast_norm_pt(x[p.pt]), c, s);  apply_ry(sv, k, c, s);
        get_cs(fast_norm_phi(x[p.phi]), c, s); apply_rz(sv, k, c, s);
    }
}

// Run one FAST block. `w` is the flat (DEPTH*n_wires*NROT) RX angle array;
// `delta` is the trainable scalar added to π/2 for this block's CRX entangler
// (pass 0.0 for the MET 1-wire block where no entangler is applied).
//
// KEY DIFFERENCE vs qae_jet_split: encode() is called ONLY ONCE at the start.
// The depth loop just applies RX rotations + the CRX/ring entangler — no
// per-layer data re-upload. This halves the rotation gate count vs the
// original A6 kernel.
template <int NQ>
void run_block(StateVec<NQ>& sv, const double x[56], const PIdx* parts,
               int n_wires, bool has_eta, const double* w, double delta) {
    double c, s;
    sv.init_zero();
    encode(sv, x, parts, n_wires, has_eta);                 // initial upload (ONLY)
    const double entangler_angle = QAE_ENTANGLER_BASE_ANGLE + delta;
    for (int d = 0; d < QAE_DEPTH; ++d) {
        // NO data re-upload here (vs qae_jet_split's per-layer encode call).
        for (int k = 0; k < n_wires; ++k) {
            double rx = w[(d * n_wires + k) * QAE_NROT + 0];
            get_cs(rx, c, s); apply_rx(sv, k, c, s);
            // NROT=1: only RX trainable per wire (vs qae_jet_split's RX+RZ).
        }
        if (n_wires > 1) {                                  // CRX ring entangler
            get_cs(entangler_angle, c, s);
            for (int k = 0; k < n_wires; ++k) {
                int t = (k + 1) % n_wires;
                apply_crx(sv, k, t, c, s);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public kernel — 5 block circuits.
// ---------------------------------------------------------------------------
QAE_BlockOutputs qae_run_all_blocks(const double x[56]) {
    QAE_BlockOutputs o;
    {  // block0: MET (1 wire, no eta, no entangler, no δ)
        StateVec<1> sv;
        run_block(sv, x, MET_P, 1, false, QAE_MET_W, /*delta=*/0.0);
        o.met_z = measure_expZ(sv, 0);
    }
    {  // block1: ele (4 wires, trash = {2,3})
        StateVec<4> sv;
        run_block(sv, x, ELE_P, 4, true, QAE_ELE_W,
                  QAE_DELTA_ELE);
        o.ele_z = {measure_expZ(sv, 2), measure_expZ(sv, 3)};
    }
    {  // block2: mu (4 wires, trash = {2,3})
        StateVec<4> sv;
        run_block(sv, x, MU_P, 4, true, QAE_MU_W,
                  QAE_DELTA_MU);
        o.mu_z = {measure_expZ(sv, 2), measure_expZ(sv, 3)};
    }
    {  // block3: jet0 (5 wires j0..j4, trash = {3,4})
        StateVec<5> sv;
        run_block(sv, x, JET0_P, 5, true, QAE_JET0_W,
                  QAE_DELTA_JET0);
        o.jet0_z = {measure_expZ(sv, 3), measure_expZ(sv, 4)};
    }
    {  // block4: jet1 (5 wires j5..j9, trash = {3,4})
        StateVec<5> sv;
        run_block(sv, x, JET1_P, 5, true, QAE_JET1_W,
                  QAE_DELTA_JET1);
        o.jet1_z = {measure_expZ(sv, 3), measure_expZ(sv, 4)};
    }
    return o;
}

inline double trash_excitation_from_z(double z) { return 0.5 * (1.0 - z); }

std::array<double, QAE_NUM_TRASH> qae_perwire_excitation(
    const QAE_BlockOutputs& o) {
    // 9-dim order matches the python cache schema (block-spec iteration
    // order: met, ele, mu, jet0, jet1):
    //   [met, ele0, ele1, mu0, mu1, jet0_0, jet0_1, jet1_0, jet1_1]
    return {
        trash_excitation_from_z(o.met_z),
        trash_excitation_from_z(o.ele_z[0]),  trash_excitation_from_z(o.ele_z[1]),
        trash_excitation_from_z(o.mu_z[0]),   trash_excitation_from_z(o.mu_z[1]),
        trash_excitation_from_z(o.jet0_z[0]), trash_excitation_from_z(o.jet0_z[1]),
        trash_excitation_from_z(o.jet1_z[0]), trash_excitation_from_z(o.jet1_z[1]),
    };
}

double qae_topk_z_score(
    const std::array<double, QAE_NUM_TRASH>& exc) {
    std::array<double, QAE_NUM_TRASH> zpos;
    for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        double z = (exc[i] - QAE_WIRE_MU[i]) *
                   QAE_WIRE_INV_SIGMA[i];
        zpos[i] = z > 0.0 ? z : 0.0;
    }
    std::sort(zpos.begin(), zpos.end(), std::greater<double>());
    double acc = 0.0;
    for (int i = 0; i < QAE_TOPK && i < QAE_NUM_TRASH; ++i)
        acc += zpos[i];
    return acc;
}

double qae_anomaly_score_ref(const double x[56]) {
    QAE_BlockOutputs bo = qae_run_all_blocks(x);
    auto exc = qae_perwire_excitation(bo);
    return qae_topk_z_score(exc);
}

bool qae_trigger(const double x[56]) {
    return qae_anomaly_score_ref(x) >= QAE_TRIGGER_THRESHOLD;
}

bool qae_trigger_at(const double x[56], double threshold) {
    return qae_anomaly_score_ref(x) >= threshold;
}
