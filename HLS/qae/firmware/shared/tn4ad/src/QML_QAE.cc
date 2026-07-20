//================================
// A6 Quantum Autoencoder (QAE) — Xilinx HLS port (FINAL deployed model)
//
// Source of truth: qvae/models/quantum_encoding.py (norm_scheme="physics")
//                   Test.cc can do a per-event HW vs SW comparison in csim)
//
// Four independent quantum circuits (MET, electrons, muons, jets). Each is a
// depth-2 data-re-upload "ablation/hwe" ansatz with a CRX RING entangler and
// a per-block trainable δ scalar on the entangler angle:
//
//   encode                                       (initial data upload)
//   repeat DEPTH times:
//       encode                                   (data re-upload)
//       for each wire k:  RX(w[d,k,0]) ; RZ(w[d,k,1])     (trainable locals)
//       if n_wires > 1:   CRX(π/2 + δ_block, k, (k+1) % n_wires) for k in 0..n-1
//   measure <Z> on the trash wires
// encode = RX(eta) RY(pt) RZ(phi) per wire (RY(pt) RZ(phi) only for MET).
//
// The 9 trash-wire excitations p = (1-<Z>)/2 feed a per-wire z-score head:
// z = (p - mu)/sigma, clamp to positive, sum the top-2 (anomaly score).
// (Head is identical to qae_v4 — bit-exact-validated; only the encoder differs.)
//
// scalars (ele/mu/jet) are flat-packed into weights1_data[QAE_WEIGHTS_TOTAL]
// (offsets in defines.h). load_weights() pulls them from the weights_axi
// m_axi port into per-block local buffers. Inputs arrive PHYSICS-normalized
// via encoded_input_axi (Test.cc applies the log-pt normalization) so no
// re-normalization here.
//================================

#include <hls_math.h>
#include "QML_QAE.h"
#include "qae_weights.h"   // static const QAE_*_W[] + QAE_DELTA_*
#include "qae_perwire_stats.h"   // QAE_WIRE_MU[], QAE_WIRE_INV_SIGMA[]
#include "qae_precomp_cs.h"   // QAE_DELTA_{ELE,MU,JET0,JET1}_{C,S} — precomputed cos/sin for entangler δ

// ========================== Trig helper ==========================
// Returns cos(theta/2), sin(theta/2) for a rotation angle theta.
//
// B4.2: when TN4AD_B4_2=1 (default), get_cs is a real function (INLINE off)
// and tn4ad caps it to ONE HLS instance via ALLOCATION limit=1. Stops trig
// hardware from being duplicated at every call site (~30+ inlined hls::cosf/
// sinf pairs per event was the root cause of MET being 44k LUT).
#if TN4AD_B4_2
static void get_cs(qae_t x, qae_t& c, qae_t& s) {
    #pragma HLS INLINE off
    float half_x = 0.5f * (float)x;
    c = qae_t(hls::cosf(half_x));
    s = qae_t(hls::sinf(half_x));
}
#else
static inline void get_cs(qae_t x, qae_t& c, qae_t& s) {
    #pragma HLS INLINE
    float half_x = 0.5f * (float)x;
    c = qae_t(hls::cosf(half_x));
    s = qae_t(hls::sinf(half_x));
}
#endif

// ========================== 1-qubit gate primitives ==========================
// Small inlinable helpers that apply RX/RY/RZ to a single 2-amplitude state
// (alpha, beta). Used twice in Batch 2:
//   1. compute_first_stack — evolve column 0 of U0_k for one wire (cheap, no
//      1024-state passes — just 2 amplitudes).
//   2. compute_second_stack — evolve a full 2x2 U1_k matrix by calling each
//      gate once per column (column 0 = (m00,m10), column 1 = (m01,m11)).
// Math identical to the multi-qubit apply_rx/ry/rz in the existing kernel,
// just specialised to a single 2-amplitude pair (no banking, no 5-phase split).

static inline void apply_rx_1q(cx_t& a, cx_t& b, qae_t c, qae_t s) {
    #pragma HLS INLINE
    // RX(theta) = [[c, -i s], [-i s, c]]
    cx_t ap, bp;
    ap.re =  c * a.re + s * b.im;
    ap.im =  c * a.im - s * b.re;
    bp.re =  s * a.im + c * b.re;
    bp.im = -s * a.re + c * b.im;
    a = ap; b = bp;
}

static inline void apply_ry_1q(cx_t& a, cx_t& b, qae_t c, qae_t s) {
    #pragma HLS INLINE
    // RY(theta) = [[c, -s], [s, c]]   (real-valued)
    cx_t ap, bp;
    ap.re = c * a.re - s * b.re;
    ap.im = c * a.im - s * b.im;
    bp.re = s * a.re + c * b.re;
    bp.im = s * a.im + c * b.im;
    a = ap; b = bp;
}

static inline void apply_rz_1q(cx_t& a, cx_t& b, qae_t c, qae_t s) {
    #pragma HLS INLINE
    // RZ(theta) = diag(e^{-i th/2}, e^{+i th/2})
    cx_t ap, bp;
    ap.re = c * a.re + s * a.im;       // a * (c - i s)
    ap.im = c * a.im - s * a.re;
    bp.re = c * b.re - s * b.im;       // b * (c + i s)
    bp.im = c * b.im + s * b.re;
    a = ap; b = bp;
}

// Step 5 / Batch 9 extension: type-parameterised 1q gates operating on
// FOUR scalar refs (a_re, a_im, b_re, b_im) of type T. compute_first_stack
// and compute_second_stack instantiate these with T=mul_t, so the chained
// 8-deep (first stack) and 10-deep × 2-columns (second stack) gate sequences
// run entirely in mul_t — no AP_RND+AP_SAT step between consecutive gates.
// The final boundary cast happens when writing alpha[k]/beta[k]/u**[k].
template<typename T>
static inline void apply_rx_1q_t(T& a_re, T& a_im, T& b_re, T& b_im,
                                 qae_t c, qae_t s) {
    #pragma HLS INLINE
    T ap_re =  c * a_re + s * b_im;
    T ap_im =  c * a_im - s * b_re;
    T bp_re =  s * a_im + c * b_re;
    T bp_im = -s * a_re + c * b_im;
    a_re = ap_re; a_im = ap_im;
    b_re = bp_re; b_im = bp_im;
}

template<typename T>
static inline void apply_ry_1q_t(T& a_re, T& a_im, T& b_re, T& b_im,
                                 qae_t c, qae_t s) {
    #pragma HLS INLINE
    T ap_re = c * a_re - s * b_re;
    T ap_im = c * a_im - s * b_im;
    T bp_re = s * a_re + c * b_re;
    T bp_im = s * a_im + c * b_im;
    a_re = ap_re; a_im = ap_im;
    b_re = bp_re; b_im = bp_im;
}

template<typename T>
static inline void apply_rz_1q_t(T& a_re, T& a_im, T& b_re, T& b_im,
                                 qae_t c, qae_t s) {
    #pragma HLS INLINE
    T ap_re = c * a_re + s * a_im;     // a * (c - i s)
    T ap_im = c * a_im - s * a_re;
    T bp_re = c * b_re - s * b_im;     // b * (c + i s)
    T bp_im = c * b_im + s * b_re;
    a_re = ap_re; a_im = ap_im;
    b_re = bp_re; b_im = bp_im;
}

// ========================== Input loading ==========================
// Copy the encoded-input m_axi port into a local qae_t buffer. Pulled into
// its own function so the loop reading from the input port is in its own
// DATAFLOW process (avoids the PIPELINE-rewind-on-input-port warning that
// fires when the read loop sits in the top-level region).
static void load_input(
    const data_t encoded_input_axi[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN]
) {
    #pragma HLS INLINE off
    LOAD_INPUT_I: for (int i = 0; i < SMPO_INPUT_SITES; i++) {
        LOAD_INPUT_J: for (int j = 0; j < SMPO_PHYS_IN; j++) {
            #pragma HLS PIPELINE II=1
            encoded_input[i][j] = qae_t(encoded_input_axi[i][j]);
        }
    }
}

// ========================== Weight loading ==========================
// Copy the QAE_WEIGHTS_TOTAL weights from the AXI master into per-block RAW
// angle buffers, per-wire scoring stats, and the 3 trainable entangler δ
// scalars (one each for ele/mu/jet — MET has no entangler). Rotation angles
// + deltas live in qae_t (range ±4 covers their ±pi/±π span); the stats
// need score_t because inv_sigma reaches ~4.3e3 in v6.
static void load_weights(
    const data_t weights_axi[QAE_WEIGHTS_TOTAL],
    qae_t met_w[QAE_MET_W_LEN],
    qae_t ele_w[QAE_ELE_W_LEN],
    qae_t mu_w[QAE_MU_W_LEN],
    qae_t jet0_w[QAE_JET0_W_LEN],
    qae_t jet1_w[QAE_JET1_W_LEN],
    score_t wire_mu[QAE_NUM_TRASH],
    score_t wire_inv_sigma[QAE_NUM_TRASH],
    qae_t delta_ele[1],
    qae_t delta_mu[1],
    qae_t delta_jet0[1],
    qae_t delta_jet1[1]
) {
    #pragma HLS INLINE off

    // qae: source weights from static const ROMs instead of AXI port.
    // Eliminates the ~134-cyc AXI-read bottleneck that was gating the DATAFLOW II.
    // All loops UNROLL → ~1-cycle population. weights_axi argument retained for
    // ABI compatibility but unused.
    (void)weights_axi;
    LOAD_MET: for (int k = 0; k < QAE_MET_W_LEN; k++) {
        #pragma HLS UNROLL
        met_w[k] = qae_t(QAE_MET_W[k]);
    }
    LOAD_ELE: for (int k = 0; k < QAE_ELE_W_LEN; k++) {
        #pragma HLS UNROLL
        ele_w[k] = qae_t(QAE_ELE_W[k]);
    }
    LOAD_MU: for (int k = 0; k < QAE_MU_W_LEN; k++) {
        #pragma HLS UNROLL
        mu_w[k] = qae_t(QAE_MU_W[k]);
    }
    LOAD_JET0: for (int k = 0; k < QAE_JET0_W_LEN; k++) {
        #pragma HLS UNROLL
        jet0_w[k] = qae_t(QAE_JET0_W[k]);
    }
    LOAD_JET1: for (int k = 0; k < QAE_JET1_W_LEN; k++) {
        #pragma HLS UNROLL
        jet1_w[k] = qae_t(QAE_JET1_W[k]);
    }
    LOAD_STATS: for (int k = 0; k < QAE_NUM_TRASH; k++) {
        #pragma HLS UNROLL
        wire_mu[k]        = score_t(QAE_WIRE_MU[k]);
        wire_inv_sigma[k] = score_t(QAE_WIRE_INV_SIGMA[k]);
    }
    delta_ele[0]  = qae_t(QAE_DELTA_ELE);
    delta_mu[0]   = qae_t(QAE_DELTA_MU);
    delta_jet0[0] = qae_t(QAE_DELTA_JET0);
    delta_jet1[0] = qae_t(QAE_DELTA_JET1);
}

// ========================== Multi-qubit gate operations ==========================
// Batch 2 removed the dense per-gate apply_rx<NQ> / apply_ry<NQ> / apply_rz<NQ>
// helpers — the entire local-gate stack is now fused into apply_u2<NQ> (full
// 2x2) for the second layer and into init_product_state<NQ> (direct tensor
// product of NQ single-qubit columns) for the first layer. The only
// multi-qubit gates the synthesis kernel still uses are apply_crx_sparse<NQ,C,T>
// (declared below, used by the ring entangler) and apply_u2<NQ>.

// L3+L4 (CRX-only): Sparse template-specialized Controlled-RX.
//
// CRX = block-diag(I, RX(theta)) over |control target⟩. The dense version
// previously iterated all 2^(NQ-1) target-pairs with a conditional that wrote
// the identity when control=|0⟩. That's wasted work: HALF/2 iterations are
// pure identity copies and HALF/2 are the real RX update. This sparse version
// enumerates ONLY the 2^(NQ-2) ACTIVE pairs (control bit = 1, target bit = 0
// in idx_lo). For NQ=10 the loop trip count drops 512 -> 256.
//
// Control C and Target T are TEMPLATE parameters so all the bit-insertion
// masks (POS_LO, POS_HI, MASK_LOW/MID/HIGH) are compile-time constants and
// HLS can constant-fold the index math. This requires the entangler caller
// to use template-specialized edges (see entangler_layer<4>/<10> below).
//
// 5-phase banking split kept so the jet block (NQ=10, cyclic factor=16) stays
// II=1 even for ring edges where stride=1 (the wrap edge target=0) or where
// idx_lo and idx_lo|TB land in the same bank.
template<int NQ, int C, int T>
void apply_crx_sparse(cx_t sv[1 << NQ], qae_t c, qae_t s) {
    #pragma HLS INLINE off
    static_assert(C != T,              "CRX: control == target");
    static_assert(C >= 0 && C < NQ,    "CRX: control wire out of range");
    static_assert(T >= 0 && T < NQ,    "CRX: target wire out of range");

    // Enumeration: p in [0, N_ACTIVE) parameterises the NQ-2 "free" bits of
    // idx_lo. Bit C is always 1, bit T is always 0, everything else comes
    // from p inserted at the non-C / non-T bit positions.
    constexpr int N_ACTIVE = 1 << (NQ - 2);
    constexpr int CB = 1 << C;
    constexpr int TB = 1 << T;

    constexpr int POS_LO   = (C < T) ? C : T;
    constexpr int POS_HI   = (C < T) ? T : C;
    constexpr int MASK_LOW  = (1 << POS_LO) - 1;                              // p bits below POS_LO
    constexpr int MASK_MID  = (POS_HI > POS_LO + 1)
                              ? (((1 << (POS_HI - 1)) - 1) & ~MASK_LOW) : 0;  // p bits between
    constexpr int MASK_HIGH = ((1 << (NQ - 2)) - 1) & ~MASK_LOW & ~MASK_MID;  // p bits above POS_HI

    cx_t in_lo[N_ACTIVE];
    cx_t in_hi[N_ACTIVE];
    cx_t out_lo[N_ACTIVE];
    cx_t out_hi[N_ACTIVE];
#if TN4AD_T1
    // T1: BRAM-bound scratch (see apply_u2 for rationale).
    #pragma HLS BIND_STORAGE variable=in_lo  type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=in_hi  type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=out_lo type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=out_hi type=ram_2p impl=bram
#endif

    READ_CRX_SPARSE_LO: for (int p = 0; p < N_ACTIVE; ++p) {
        #pragma HLS PIPELINE II=1
        int low  =  p & MASK_LOW;
        int mid  = (p & MASK_MID)  << 1;        // skip bit POS_LO
        int high = (p & MASK_HIGH) << 2;        // skip bits POS_LO and POS_HI
        int idx_lo = low | mid | high | CB;     // bit C = 1, bit T = 0 by construction
        in_lo[p] = sv[idx_lo];
    }
    READ_CRX_SPARSE_HI: for (int p = 0; p < N_ACTIVE; ++p) {
        #pragma HLS PIPELINE II=1
        int low  =  p & MASK_LOW;
        int mid  = (p & MASK_MID)  << 1;
        int high = (p & MASK_HIGH) << 2;
        int idx_lo = low | mid | high | CB;
        in_hi[p] = sv[idx_lo | TB];
    }

    // GATE: RX always (no per-iteration control-bit conditional needed).
    GATE_CRX_SPARSE: for (int p = 0; p < N_ACTIVE; ++p) {
        #pragma HLS PIPELINE II=1
        cx_t a = in_lo[p];
        cx_t b = in_hi[p];

        // RX(theta) = [[c, -i s], [-i s, c]]  applied to (a, b).
        mul_t c_are = c * a.re;
        mul_t c_aim = c * a.im;
        mul_t c_bre = c * b.re;
        mul_t c_bim = c * b.im;
        mul_t s_are = s * a.re;
        mul_t s_aim = s * a.im;
        mul_t s_bre = s * b.re;
        mul_t s_bim = s * b.im;
        #pragma HLS BIND_OP variable=c_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY

        cx_t ap, bp;
        ap.re = c_are + s_bim;
        ap.im = c_aim - s_bre;
        bp.re = s_aim + c_bre;
        bp.im = -s_are + c_bim;

        out_lo[p] = ap;
        out_hi[p] = bp;
    }

    WRITE_CRX_SPARSE_LO: for (int p = 0; p < N_ACTIVE; ++p) {
        #pragma HLS PIPELINE II=1
        int low  =  p & MASK_LOW;
        int mid  = (p & MASK_MID)  << 1;
        int high = (p & MASK_HIGH) << 2;
        int idx_lo = low | mid | high | CB;
        sv[idx_lo] = out_lo[p];
    }
    WRITE_CRX_SPARSE_HI: for (int p = 0; p < N_ACTIVE; ++p) {
        #pragma HLS PIPELINE II=1
        int low  =  p & MASK_LOW;
        int mid  = (p & MASK_MID)  << 1;
        int high = (p & MASK_HIGH) << 2;
        int idx_lo = low | mid | high | CB;
        sv[idx_lo | TB] = out_hi[p];
    }
}

#if TN4AD_T2

#if TN4AD_B4_4
// B4.4: Precomputed CRX ring-edge active-pair index ROMs. The Batch 3
// shared CRX computed the active-pair indices at runtime from masks
// derived from (control, target) — variable shifts on the critical path.
// These ROMs move the address arithmetic to BRAM: one read per cycle,
// no shift/mask logic. Tables are constexpr-built at compile time so the
// values come straight from the constexpr inverse of the runtime formula.
constexpr int crx_compute_idx_lo(int NQ, int control, int target, int p) {
    int pos_lo = (control < target) ? control : target;
    int pos_hi = (control < target) ? target : control;
    int mask_low  = (1 << pos_lo) - 1;
    int mask_mid  = (pos_hi > pos_lo + 1)
                    ? (((1 << (pos_hi - 1)) - 1) & ~mask_low) : 0;
    int mask_high = ((1 << (NQ - 2)) - 1) & ~mask_low & ~mask_mid;
    int low  =  p & mask_low;
    int mid  = (p & mask_mid)  << 1;
    int high = (p & mask_high) << 2;
    return low | mid | high | (1 << control);
}

template<int NQ>
struct CRXRingIdxTables {
    static constexpr int N_EDGES  = NQ;
    static constexpr int N_ACTIVE = 1 << (NQ - 2);
    int lo[N_EDGES][N_ACTIVE];
    int hi[N_EDGES][N_ACTIVE];
    constexpr CRXRingIdxTables() : lo{}, hi{} {
        for (int e = 0; e < N_EDGES; ++e) {
            int control = e;
            int target  = (e + 1) % NQ;
            int TB = 1 << target;
            for (int p = 0; p < N_ACTIVE; ++p) {
                int v = crx_compute_idx_lo(NQ, control, target, p);
                lo[e][p] = v;
                hi[e][p] = v | TB;
            }
        }
    }
};

static constexpr CRXRingIdxTables<5>  CRX_RING_5Q;
static constexpr CRXRingIdxTables<4>  CRX_RING_4Q;
// CRXRingIdxTables<10> CRX_RING_JET dropped — NQ=10 jet path is dead in jet_split.
#endif // TN4AD_B4_4

// T2: Shared CRX engine — runtime edge_id instead of N template instances.
// Math, banking pattern, gate order, sparse active-pair enumeration all
// identical to apply_crx_sparse<NQ,C,T>. When B4_4=1, address arithmetic
// is replaced by ROM lookups; when B4_4=0, the Batch 3 runtime-mask path
// is kept for A/B testing.
template<int NQ>
void apply_crx_sparse_shared(cx_t sv[1 << NQ], int edge_id, qae_t c, qae_t s) {
    #pragma HLS INLINE off

    constexpr int N_ACTIVE = 1 << (NQ - 2);

#if !TN4AD_B4_4
    // B4_4 disabled: compute masks at runtime (Batch 3 path).
    const int control = edge_id;
    const int target  = (edge_id + 1) % NQ;
    const int CB = 1 << control;
    const int TB = 1 << target;
    const int pos_lo = (control < target) ? control : target;
    const int pos_hi = (control < target) ? target : control;
    const int mask_low  = (1 << pos_lo) - 1;
    const int mask_mid  = (pos_hi > pos_lo + 1)
                          ? (((1 << (pos_hi - 1)) - 1) & ~mask_low) : 0;
    const int mask_high = ((1 << (NQ - 2)) - 1) & ~mask_low & ~mask_mid;
#endif

    cx_t in_lo[N_ACTIVE];
    cx_t in_hi[N_ACTIVE];
    cx_t out_lo[N_ACTIVE];
    cx_t out_hi[N_ACTIVE];
    // Storage strategy: same NQ-aware policy as apply_u2 (Step 3).
    //   NQ=4 (ele/mu):       N_ACTIVE=4   — registers (complete partition).
    //   NQ=5 (jet0/jet1):    N_ACTIVE=8   — registers (complete partition).
    //   NQ=10 (legacy jet):  N_ACTIVE=256 — BRAM via T1.
    if constexpr (NQ == 4) {
        #pragma HLS ARRAY_PARTITION variable=in_lo  complete
        #pragma HLS ARRAY_PARTITION variable=in_hi  complete
        #pragma HLS ARRAY_PARTITION variable=out_lo complete
        #pragma HLS ARRAY_PARTITION variable=out_hi complete
    }
    else if constexpr (NQ == 5) {
        #pragma HLS ARRAY_PARTITION variable=in_lo  complete
        #pragma HLS ARRAY_PARTITION variable=in_hi  complete
        #pragma HLS ARRAY_PARTITION variable=out_lo complete
        #pragma HLS ARRAY_PARTITION variable=out_hi complete
    }

    READ_CRX_SHARED_LO: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        int idx_lo;
#if TN4AD_B4_4
        if constexpr (NQ == 5) idx_lo = CRX_RING_5Q.lo[edge_id][p];
        else                   idx_lo = CRX_RING_4Q.lo[edge_id][p];
#else
        int low  =  p & mask_low;
        int mid  = (p & mask_mid)  << 1;
        int high = (p & mask_high) << 2;
        idx_lo = low | mid | high | CB;
#endif
        in_lo[p] = sv[idx_lo];
    }
    READ_CRX_SHARED_HI: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        int idx_hi;
#if TN4AD_B4_4
        if constexpr (NQ == 5) idx_hi = CRX_RING_5Q.hi[edge_id][p];
        else                   idx_hi = CRX_RING_4Q.hi[edge_id][p];
#else
        int low  =  p & mask_low;
        int mid  = (p & mask_mid)  << 1;
        int high = (p & mask_high) << 2;
        idx_hi = (low | mid | high | CB) | TB;
#endif
        in_hi[p] = sv[idx_hi];
    }

#if TN4AD_B6_1
    // B6.1: Same MUL/ADD split as B5.1, applied to the shared CRX engine.
    // Stores the 8 qae_t partials in BRAM-backed scratch so HLS can register
    // between the multiply DSPs and the final add/sub/round path. Bit-equivalent.
    qae_t c_are_arr[N_ACTIVE], c_aim_arr[N_ACTIVE];
    qae_t c_bre_arr[N_ACTIVE], c_bim_arr[N_ACTIVE];
    qae_t s_are_arr[N_ACTIVE], s_aim_arr[N_ACTIVE];
    qae_t s_bre_arr[N_ACTIVE], s_bim_arr[N_ACTIVE];
    #pragma HLS BIND_STORAGE variable=c_are_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=c_aim_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=c_bre_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=c_bim_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=s_are_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=s_aim_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=s_bre_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=s_bim_arr type=ram_2p impl=bram

    GATE_CRX_MUL: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        cx_t a = in_lo[p];
        cx_t b = in_hi[p];

        mul_t c_are = c * a.re;
        mul_t c_aim = c * a.im;
        mul_t c_bre = c * b.re;
        mul_t c_bim = c * b.im;
        mul_t s_are = s * a.re;
        mul_t s_aim = s * a.im;
        mul_t s_bre = s * b.re;
        mul_t s_bim = s * b.im;
        #pragma HLS BIND_OP variable=c_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY

        c_are_arr[p] = c_are;
        c_aim_arr[p] = c_aim;
        c_bre_arr[p] = c_bre;
        c_bim_arr[p] = c_bim;
        s_are_arr[p] = s_are;
        s_aim_arr[p] = s_aim;
        s_bre_arr[p] = s_bre;
        s_bim_arr[p] = s_bim;
    }

    GATE_CRX_ADD: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        cx_t ap, bp;
        ap.re = c_are_arr[p] + s_bim_arr[p];
        ap.im = c_aim_arr[p] - s_bre_arr[p];
        bp.re = s_aim_arr[p] + c_bre_arr[p];
        bp.im = -s_are_arr[p] + c_bim_arr[p];

        out_lo[p] = ap;
        out_hi[p] = bp;
    }
#else
    GATE_CRX_SHARED: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        cx_t a = in_lo[p];
        cx_t b = in_hi[p];

        // RX(theta) = [[c, -i s], [-i s, c]]  applied to (a, b).
        mul_t c_are = c * a.re;
        mul_t c_aim = c * a.im;
        mul_t c_bre = c * b.re;
        mul_t c_bim = c * b.im;
        mul_t s_are = s * a.re;
        mul_t s_aim = s * a.im;
        mul_t s_bre = s * b.re;
        mul_t s_bim = s * b.im;
        #pragma HLS BIND_OP variable=c_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=c_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=s_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY

        cx_t ap, bp;
        ap.re = c_are + s_bim;
        ap.im = c_aim - s_bre;
        bp.re = s_aim + c_bre;
        bp.im = -s_are + c_bim;

        out_lo[p] = ap;
        out_hi[p] = bp;
    }
#endif

    WRITE_CRX_SHARED_LO: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        int idx_lo;
#if TN4AD_B4_4
        if constexpr (NQ == 5) idx_lo = CRX_RING_5Q.lo[edge_id][p];
        else                   idx_lo = CRX_RING_4Q.lo[edge_id][p];
#else
        int low  =  p & mask_low;
        int mid  = (p & mask_mid)  << 1;
        int high = (p & mask_high) << 2;
        idx_lo = low | mid | high | CB;
#endif
        sv[idx_lo] = out_lo[p];
    }
    WRITE_CRX_SHARED_HI: for (int p = 0; p < N_ACTIVE; ++p) {
#if TN4AD_B25_UNROLL_CRX_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        int idx_hi;
#if TN4AD_B4_4
        if constexpr (NQ == 5) idx_hi = CRX_RING_5Q.hi[edge_id][p];
        else                   idx_hi = CRX_RING_4Q.hi[edge_id][p];
#else
        int low  =  p & mask_low;
        int mid  = (p & mask_mid)  << 1;
        int high = (p & mask_high) << 2;
        idx_hi = (low | mid | high | CB) | TB;
#endif
        sv[idx_hi] = out_hi[p];
    }
}
#endif // TN4AD_T2


#if TN4AD_B18_CRX_PAIR_LOW_JET
template<int EDGE, int C, int T>
static void apply_crx_jet_edge_pair(cx_t sv[1024], qae_t c, qae_t s) {
    #pragma HLS INLINE off
    static_assert(C >= 0 && C < 10, "jet CRX control out of range");
    static_assert(T >= 0 && T < 10, "jet CRX target out of range");
    static_assert(C != T, "jet CRX control == target");
    if constexpr (T < 4) {
        constexpr int N_ACTIVE = 256;
        constexpr int CB = 1 << C;
        constexpr int TB = 1 << T;
        constexpr int POS_LO = (C < T) ? C : T;
        constexpr int POS_HI = (C < T) ? T : C;
        constexpr int MASK_LOW = (1 << POS_LO) - 1;
        constexpr int MASK_MID = (POS_HI > POS_LO + 1) ? (((1 << (POS_HI - 1)) - 1) & ~MASK_LOW) : 0;
        constexpr int MASK_HIGH = ((1 << 8) - 1) & ~MASK_LOW & ~MASK_MID;
        cx_t in_lo[N_ACTIVE], in_hi[N_ACTIVE], out_lo[N_ACTIVE], out_hi[N_ACTIVE];
        #pragma HLS BIND_STORAGE variable=in_lo  type=ram_2p impl=bram
        #pragma HLS BIND_STORAGE variable=in_hi  type=ram_2p impl=bram
        #pragma HLS BIND_STORAGE variable=out_lo type=ram_2p impl=bram
        #pragma HLS BIND_STORAGE variable=out_hi type=ram_2p impl=bram
        READ_CRX_JET_PAIR: for (int q = 0; q < N_ACTIVE; ++q) {
            #pragma HLS PIPELINE II=1
            int low = q & MASK_LOW;
            int mid = (q & MASK_MID) << 1;
            int high = (q & MASK_HIGH) << 2;
            int idx_lo = low | mid | high | CB;
            in_lo[q] = sv[idx_lo];
            in_hi[q] = sv[idx_lo | TB];
        }
        GATE_CRX_JET_PAIR: for (int q = 0; q < N_ACTIVE; ++q) {
            #pragma HLS PIPELINE II=1
            cx_t a = in_lo[q];
            cx_t b = in_hi[q];
            mul_t c_are = c * a.re;
            mul_t c_aim = c * a.im;
            mul_t c_bre = c * b.re;
            mul_t c_bim = c * b.im;
            mul_t s_are = s * a.re;
            mul_t s_aim = s * a.im;
            mul_t s_bre = s * b.re;
            mul_t s_bim = s * b.im;
            #pragma HLS BIND_OP variable=c_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=c_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=c_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=c_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=s_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=s_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=s_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=s_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            cx_t ap, bp;
            ap.re = c_are + s_bim;
            ap.im = c_aim - s_bre;
            bp.re = s_aim + c_bre;
            bp.im = -s_are + c_bim;
            out_lo[q] = ap;
            out_hi[q] = bp;
        }
        WRITE_CRX_JET_PAIR: for (int q = 0; q < N_ACTIVE; ++q) {
            #pragma HLS PIPELINE II=1
            int low = q & MASK_LOW;
            int mid = (q & MASK_MID) << 1;
            int high = (q & MASK_HIGH) << 2;
            int idx_lo = low | mid | high | CB;
            sv[idx_lo] = out_lo[q];
            sv[idx_lo | TB] = out_hi[q];
        }
    } else {
#if TN4AD_T2
        apply_crx_sparse_shared<10>(sv, EDGE, c, s);
#else
        apply_crx_sparse<10, C, T>(sv, c, s);
#endif
    }
}
#endif // TN4AD_B18_CRX_PAIR_LOW_JET

#if TN4AD_B15_CRX_INPLACE_JET
template<int EDGE, int C, int T>
static void apply_crx_jet_edge(cx_t sv[1024], qae_t c, qae_t s) {
    #pragma HLS INLINE off
    static_assert(C >= 0 && C < 10, "jet CRX control out of range");
    static_assert(T >= 0 && T < 10, "jet CRX target out of range");
    static_assert(C != T, "jet CRX control == target");
    if constexpr (T < 4) {
        constexpr int N_ACTIVE = 256;
        constexpr int CB = 1 << C;
        constexpr int TB = 1 << T;
        constexpr int POS_LO = (C < T) ? C : T;
        constexpr int POS_HI = (C < T) ? T : C;
        constexpr int MASK_LOW = (1 << POS_LO) - 1;
        constexpr int MASK_MID = (POS_HI > POS_LO + 1) ? (((1 << (POS_HI - 1)) - 1) & ~MASK_LOW) : 0;
        constexpr int MASK_HIGH = ((1 << 8) - 1) & ~MASK_LOW & ~MASK_MID;
        CRX_JET_INPLACE: for (int q = 0; q < N_ACTIVE; ++q) {
            #pragma HLS PIPELINE II=1
            int low = q & MASK_LOW;
            int mid = (q & MASK_MID) << 1;
            int high = (q & MASK_HIGH) << 2;
            int idx_lo = low | mid | high | CB;
            int idx_hi = idx_lo | TB;
            cx_t a = sv[idx_lo];
            cx_t b = sv[idx_hi];
            mul_t c_are = c * a.re;
            mul_t c_aim = c * a.im;
            mul_t c_bre = c * b.re;
            mul_t c_bim = c * b.im;
            mul_t s_are = s * a.re;
            mul_t s_aim = s * a.im;
            mul_t s_bre = s * b.re;
            mul_t s_bim = s * b.im;
            #pragma HLS BIND_OP variable=c_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=c_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=c_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=c_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=s_are op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=s_aim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=s_bre op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=s_bim op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            cx_t ap, bp;
            ap.re = c_are + s_bim;
            ap.im = c_aim - s_bre;
            bp.re = s_aim + c_bre;
            bp.im = -s_are + c_bim;
            sv[idx_lo] = ap;
            sv[idx_hi] = bp;
        }
    } else {
#if TN4AD_T2
        apply_crx_sparse_shared<10>(sv, EDGE, c, s);
#else
        apply_crx_sparse<10, C, T>(sv, c, s);
#endif
    }
}
#endif // TN4AD_B15_CRX_INPLACE_JET

#if TN4AD_B4_5
// B4.5: Precomputed apply_u2 per-wire index ROMs. The Batch 3 apply_u2
// computed (idx_lo, idx_hi) at runtime from `wire`:
//     stride = 1 << wire
//     low_mask = stride - 1
//     hi = (p & ~low_mask) << 1
//     lo = p & low_mask
//     idx_lo = hi | lo ; idx_hi = idx_lo | stride
// Variable shifts on `wire` add LUT logic on the address path. These ROMs
// replace that with one BRAM read per cycle.
constexpr int u2_compute_idx_lo(int wire, int p) {
    int stride = 1 << wire;
    int low_mask = stride - 1;
    int hi = (p & ~low_mask) << 1;
    int lo = p & low_mask;
    return hi | lo;
}

template<int NQ>
struct U2IdxTables {
    static constexpr int HALF = 1 << (NQ - 1);
    int lo[NQ][HALF];
    int hi[NQ][HALF];
    constexpr U2IdxTables() : lo{}, hi{} {
        for (int w = 0; w < NQ; ++w) {
            int stride = 1 << w;
            for (int p = 0; p < HALF; ++p) {
                int v = u2_compute_idx_lo(w, p);
                lo[w][p] = v;
                hi[w][p] = v | stride;
            }
        }
    }
};

static constexpr U2IdxTables<5>  U2_IDX_5Q;
static constexpr U2IdxTables<4>  U2_IDX_4Q;
// U2IdxTables<10> U2_IDX_JET dropped — NQ=10 jet path is dead in jet_split.
#endif // TN4AD_B4_5

// L9: General single-qubit 2x2 complex unitary U applied to one wire.
//
//   [a']   [u00 u01] [a]       a' = u00*a + u01*b
//   [b'] = [u10 u11] [b]       b' = u10*a + u11*b
//
// Used by L8 to fuse the second-layer local stack into ONE statevector pass
// per wire (instead of 5 separate RX/RY/RZ/RX/RZ passes). Same 5-phase
// banking split as apply_rx so the jet block (NQ=10, cyclic factor=16)
// stays II=1 for any target wire including stride=1.
//
// Per pair: 16 real mults + 12 add/sub (vs 8 mults / 4 add/sub for apply_rx).
// DSP usage per cycle roughly doubles compared to apply_rx; cycle count
// stays the same because each phase loop still issues one new pair per cycle.
template<int NQ>
void apply_u2(cx_t sv[1 << NQ], int wire,
              cx_t u00, cx_t u01, cx_t u10, cx_t u11) {
    #pragma HLS INLINE off
    const int DIM = 1 << NQ;
    const int HALF = DIM >> 1;
#if !TN4AD_B4_5
    const int stride = 1 << wire;
    const int low_mask = stride - 1;
#endif

    cx_t in_lo[HALF];
    cx_t in_hi[HALF];
    cx_t out_lo[HALF];
    cx_t out_hi[HALF];
    // Storage strategy: NQ-aware (Batch 7 / Step 3).
    //   NQ=4 (ele/mu):       HALF=8   — too small to benefit from BRAM. Forcing
    //                                   BRAM added address-mux delay and bumped
    //                                   the 4q timing path to -2.57 ns. Use
    //                                   complete partition (pure registers).
    //   NQ=5 (jet0/jet1):    HALF=16  — small enough to keep in registers like
    //                                   NQ=4. BIND_STORAGE BRAM would buy no
    //                                   area saving but pay the address-mux
    //                                   delay; use complete partition.
    //   NQ=10 (legacy jet):  HALF=512 — left as registers it was burning ~50k
    //                                   LUTs per apply_u2 instance. Keep T1's
    //                                   BRAM bind here.
    if constexpr (NQ == 4) {
        #pragma HLS ARRAY_PARTITION variable=in_lo  complete
        #pragma HLS ARRAY_PARTITION variable=in_hi  complete
        #pragma HLS ARRAY_PARTITION variable=out_lo complete
        #pragma HLS ARRAY_PARTITION variable=out_hi complete
    }
    else if constexpr (NQ == 5) {
        #pragma HLS ARRAY_PARTITION variable=in_lo  complete
        #pragma HLS ARRAY_PARTITION variable=in_hi  complete
        #pragma HLS ARRAY_PARTITION variable=out_lo complete
        #pragma HLS ARRAY_PARTITION variable=out_hi complete
    }

    READ_U2_LO: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        int idx_lo;
#if TN4AD_B4_5
        if constexpr (NQ == 5) idx_lo = U2_IDX_5Q.lo[wire][p];
        else                   idx_lo = U2_IDX_4Q.lo[wire][p];
#else
        int hi = (p & ~low_mask) << 1;
        int lo = p & low_mask;
        idx_lo = hi | lo;
#endif
        in_lo[p] = sv[idx_lo];
    }
    READ_U2_HI: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        int idx_hi;
#if TN4AD_B4_5
        if constexpr (NQ == 5) idx_hi = U2_IDX_5Q.hi[wire][p];
        else                   idx_hi = U2_IDX_4Q.hi[wire][p];
#else
        int hi = (p & ~low_mask) << 1;
        int lo = p & low_mask;
        idx_hi = (hi | lo) | stride;
#endif
        in_hi[p] = sv[idx_hi];
    }

#if TN4AD_B5_1
    // B5.1: Split GATE_U2 into separate MUL and ADD pipeline stages.
    //
    // The old single-stage GATE_U2 chained:
    //   read -> 16 real mults -> 4 cross-add/sub -> qae_t rounding -> write
    // inside one II=1 region. That puts the complex-multiply latency PLUS
    // the final add/sub PLUS qae_t rounding-saturation on one combinational
    // path, which is what the Vitis report flagged as critical.
    //
    // The split keeps the EXACT SAME qae_t intermediates and the EXACT SAME
    // arithmetic — just stores them to BRAM-backed scratch between MUL and
    // ADD so HLS can break the path with pipeline registers. Bit-equivalent.
    qae_t u00a_re_arr[HALF], u00a_im_arr[HALF];
    qae_t u01b_re_arr[HALF], u01b_im_arr[HALF];
    qae_t u10a_re_arr[HALF], u10a_im_arr[HALF];
    qae_t u11b_re_arr[HALF], u11b_im_arr[HALF];
    #pragma HLS BIND_STORAGE variable=u00a_re_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u00a_im_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u01b_re_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u01b_im_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u10a_re_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u10a_im_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u11b_re_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u11b_im_arr type=ram_2p impl=bram

    GATE_U2_MUL: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        cx_t a = in_lo[p];
        cx_t b = in_hi[p];

        // Four complex mults: u00*a, u01*b, u10*a, u11*b (16 real mults).
        mul_t u00a_re = u00.re * a.re - u00.im * a.im;
        mul_t u00a_im = u00.re * a.im + u00.im * a.re;
        mul_t u01b_re = u01.re * b.re - u01.im * b.im;
        mul_t u01b_im = u01.re * b.im + u01.im * b.re;
        mul_t u10a_re = u10.re * a.re - u10.im * a.im;
        mul_t u10a_im = u10.re * a.im + u10.im * a.re;
        mul_t u11b_re = u11.re * b.re - u11.im * b.im;
        mul_t u11b_im = u11.re * b.im + u11.im * b.re;
        #pragma HLS BIND_OP variable=u00a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u00a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u01b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u01b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u10a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u10a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u11b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u11b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY

        u00a_re_arr[p] = u00a_re;
        u00a_im_arr[p] = u00a_im;
        u01b_re_arr[p] = u01b_re;
        u01b_im_arr[p] = u01b_im;
        u10a_re_arr[p] = u10a_re;
        u10a_im_arr[p] = u10a_im;
        u11b_re_arr[p] = u11b_re;
        u11b_im_arr[p] = u11b_im;
    }

    GATE_U2_ADD: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        cx_t ap, bp;
        ap.re = u00a_re_arr[p] + u01b_re_arr[p];
        ap.im = u00a_im_arr[p] + u01b_im_arr[p];
        bp.re = u10a_re_arr[p] + u11b_re_arr[p];
        bp.im = u10a_im_arr[p] + u11b_im_arr[p];

        out_lo[p] = ap;
        out_hi[p] = bp;
    }
#else
    GATE_U2: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        cx_t a = in_lo[p];
        cx_t b = in_hi[p];

        // Four complex mults: u00*a, u01*b, u10*a, u11*b (16 real mults).
        mul_t u00a_re = u00.re * a.re - u00.im * a.im;
        mul_t u00a_im = u00.re * a.im + u00.im * a.re;
        mul_t u01b_re = u01.re * b.re - u01.im * b.im;
        mul_t u01b_im = u01.re * b.im + u01.im * b.re;
        mul_t u10a_re = u10.re * a.re - u10.im * a.im;
        mul_t u10a_im = u10.re * a.im + u10.im * a.re;
        mul_t u11b_re = u11.re * b.re - u11.im * b.im;
        mul_t u11b_im = u11.re * b.im + u11.im * b.re;
        #pragma HLS BIND_OP variable=u00a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u00a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u01b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u01b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u10a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u10a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u11b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u11b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY

        cx_t ap, bp;
        ap.re = u00a_re + u01b_re;
        ap.im = u00a_im + u01b_im;
        bp.re = u10a_re + u11b_re;
        bp.im = u10a_im + u11b_im;

        out_lo[p] = ap;
        out_hi[p] = bp;
    }
#endif

    WRITE_U2_LO: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        int idx_lo;
#if TN4AD_B4_5
        if constexpr (NQ == 5) idx_lo = U2_IDX_5Q.lo[wire][p];
        else                   idx_lo = U2_IDX_4Q.lo[wire][p];
#else
        int hi = (p & ~low_mask) << 1;
        int lo = p & low_mask;
        idx_lo = hi | lo;
#endif
        sv[idx_lo] = out_lo[p];
    }
    WRITE_U2_HI: for (int p = 0; p < HALF; ++p) {
#if TN4AD_B26_UNROLL_U2_5Q
        #pragma HLS UNROLL
#else
        #pragma HLS PIPELINE II=1
#endif
        int idx_hi;
#if TN4AD_B4_5
        if constexpr (NQ == 5) idx_hi = U2_IDX_5Q.hi[wire][p];
        else                   idx_hi = U2_IDX_4Q.hi[wire][p];
#else
        int hi = (p & ~low_mask) << 1;
        int lo = p & low_mask;
        idx_hi = (hi | lo) | stride;
#endif
        sv[idx_hi] = out_hi[p];
    }
}

#if TN4AD_B15_U2_INPLACE_JET
template<int W>
static void apply_u2_jet_wire(cx_t sv[1024], cx_t u00, cx_t u01, cx_t u10, cx_t u11) {
    #pragma HLS INLINE off
    static_assert(W >= 0 && W < 10, "jet U2 wire out of range");
    if constexpr (W < 4) {
        constexpr int HALF = 512;
        constexpr int STRIDE = 1 << W;
        constexpr int LOW_MASK = STRIDE - 1;
        U2_JET_INPLACE: for (int p = 0; p < HALF; ++p) {
            #pragma HLS PIPELINE II=1
            int hi = (p & ~LOW_MASK) << 1;
            int lo = p & LOW_MASK;
            int idx_lo = hi | lo;
            int idx_hi = idx_lo | STRIDE;
            cx_t a = sv[idx_lo];
            cx_t b = sv[idx_hi];
            mul_t u00a_re = u00.re * a.re - u00.im * a.im;
            mul_t u00a_im = u00.re * a.im + u00.im * a.re;
            mul_t u01b_re = u01.re * b.re - u01.im * b.im;
            mul_t u01b_im = u01.re * b.im + u01.im * b.re;
            mul_t u10a_re = u10.re * a.re - u10.im * a.im;
            mul_t u10a_im = u10.re * a.im + u10.im * a.re;
            mul_t u11b_re = u11.re * b.re - u11.im * b.im;
            mul_t u11b_im = u11.re * b.im + u11.im * b.re;
            #pragma HLS BIND_OP variable=u00a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u00a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u01b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u01b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u10a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u10a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u11b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u11b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            cx_t ap, bp;
            ap.re = u00a_re + u01b_re;
            ap.im = u00a_im + u01b_im;
            bp.re = u10a_re + u11b_re;
            bp.im = u10a_im + u11b_im;
            sv[idx_lo] = ap;
            sv[idx_hi] = bp;
        }
    } else {
        apply_u2<10>(sv, W, u00, u01, u10, u11);
    }
}
#endif // TN4AD_B15_U2_INPLACE_JET


#if TN4AD_B17_U2_CONST_HIGH_JET
template<int W>
static void apply_u2_jet_wire_const_high(cx_t sv[1024], cx_t u00, cx_t u01, cx_t u10, cx_t u11) {
    #pragma HLS INLINE off
    static_assert(W >= 4 && W < 10, "const high jet U2 only covers wires 4..9");
    constexpr int HALF = 512;
    constexpr int STRIDE = 1 << W;
    constexpr int LOW_MASK = STRIDE - 1;
    cx_t in_lo[HALF], in_hi[HALF], out_lo[HALF], out_hi[HALF];
    #pragma HLS BIND_STORAGE variable=in_lo  type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=in_hi  type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=out_lo type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=out_hi type=ram_2p impl=bram

    READ_U2_JET_CONST_LO: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        int hi = (p & ~LOW_MASK) << 1;
        int lo = p & LOW_MASK;
        in_lo[p] = sv[hi | lo];
    }
    READ_U2_JET_CONST_HI: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        int hi = (p & ~LOW_MASK) << 1;
        int lo = p & LOW_MASK;
        in_hi[p] = sv[(hi | lo) | STRIDE];
    }

    qae_t u00a_re_arr[HALF], u00a_im_arr[HALF];
    qae_t u01b_re_arr[HALF], u01b_im_arr[HALF];
    qae_t u10a_re_arr[HALF], u10a_im_arr[HALF];
    qae_t u11b_re_arr[HALF], u11b_im_arr[HALF];
    #pragma HLS BIND_STORAGE variable=u00a_re_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u00a_im_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u01b_re_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u01b_im_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u10a_re_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u10a_im_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u11b_re_arr type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=u11b_im_arr type=ram_2p impl=bram

    GATE_U2_JET_CONST_MUL: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        cx_t a = in_lo[p];
        cx_t b = in_hi[p];
        mul_t u00a_re = u00.re * a.re - u00.im * a.im;
        mul_t u00a_im = u00.re * a.im + u00.im * a.re;
        mul_t u01b_re = u01.re * b.re - u01.im * b.im;
        mul_t u01b_im = u01.re * b.im + u01.im * b.re;
        mul_t u10a_re = u10.re * a.re - u10.im * a.im;
        mul_t u10a_im = u10.re * a.im + u10.im * a.re;
        mul_t u11b_re = u11.re * b.re - u11.im * b.im;
        mul_t u11b_im = u11.re * b.im + u11.im * b.re;
        #pragma HLS BIND_OP variable=u00a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u00a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u01b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u01b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u10a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u10a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u11b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u11b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        u00a_re_arr[p] = u00a_re;
        u00a_im_arr[p] = u00a_im;
        u01b_re_arr[p] = u01b_re;
        u01b_im_arr[p] = u01b_im;
        u10a_re_arr[p] = u10a_re;
        u10a_im_arr[p] = u10a_im;
        u11b_re_arr[p] = u11b_re;
        u11b_im_arr[p] = u11b_im;
    }
    GATE_U2_JET_CONST_ADD: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        cx_t ap, bp;
        ap.re = u00a_re_arr[p] + u01b_re_arr[p];
        ap.im = u00a_im_arr[p] + u01b_im_arr[p];
        bp.re = u10a_re_arr[p] + u11b_re_arr[p];
        bp.im = u10a_im_arr[p] + u11b_im_arr[p];
        out_lo[p] = ap;
        out_hi[p] = bp;
    }

    WRITE_U2_JET_CONST_LO: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        int hi = (p & ~LOW_MASK) << 1;
        int lo = p & LOW_MASK;
        sv[hi | lo] = out_lo[p];
    }
    WRITE_U2_JET_CONST_HI: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        int hi = (p & ~LOW_MASK) << 1;
        int lo = p & LOW_MASK;
        sv[(hi | lo) | STRIDE] = out_hi[p];
    }
}
#endif // TN4AD_B17_U2_CONST_HIGH_JET

#if TN4AD_B19_U2_PAIR_READ_HIGH_JET
template<int W>
static void apply_u2_jet_wire_pair_read_high(cx_t sv[1024], cx_t u00, cx_t u01, cx_t u10, cx_t u11) {
    #pragma HLS INLINE off
    static_assert(W >= 4 && W < 10, "high-wire paired-read jet U2 only covers wires 4..9");
    constexpr int HALF = 512;
    constexpr int STRIDE = 1 << W;
    constexpr int LOW_MASK = STRIDE - 1;
    cx_t in_lo[HALF], in_hi[HALF], out_lo[HALF], out_hi[HALF];
    #pragma HLS BIND_STORAGE variable=in_lo  type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=in_hi  type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=out_lo type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=out_hi type=ram_2p impl=bram

    READ_U2_JET_HIGH_PAIR: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        int hi = (p & ~LOW_MASK) << 1;
        int lo = p & LOW_MASK;
        int idx_lo = hi | lo;
        in_lo[p] = sv[idx_lo];
        in_hi[p] = sv[idx_lo | STRIDE];
    }
    GATE_U2_JET_HIGH_PAIR: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        cx_t a = in_lo[p];
        cx_t b = in_hi[p];
        mul_t u00a_re = u00.re * a.re - u00.im * a.im;
        mul_t u00a_im = u00.re * a.im + u00.im * a.re;
        mul_t u01b_re = u01.re * b.re - u01.im * b.im;
        mul_t u01b_im = u01.re * b.im + u01.im * b.re;
        mul_t u10a_re = u10.re * a.re - u10.im * a.im;
        mul_t u10a_im = u10.re * a.im + u10.im * a.re;
        mul_t u11b_re = u11.re * b.re - u11.im * b.im;
        mul_t u11b_im = u11.re * b.im + u11.im * b.re;
        #pragma HLS BIND_OP variable=u00a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u00a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u01b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u01b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u10a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u10a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u11b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        #pragma HLS BIND_OP variable=u11b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
        cx_t ap, bp;
        ap.re = u00a_re + u01b_re;
        ap.im = u00a_im + u01b_im;
        bp.re = u10a_re + u11b_re;
        bp.im = u10a_im + u11b_im;
        out_lo[p] = ap;
        out_hi[p] = bp;
    }
    WRITE_U2_JET_HIGH_LO: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        int hi = (p & ~LOW_MASK) << 1;
        int lo = p & LOW_MASK;
        sv[hi | lo] = out_lo[p];
    }
    WRITE_U2_JET_HIGH_HI: for (int p = 0; p < HALF; ++p) {
        #pragma HLS PIPELINE II=1
        int hi = (p & ~LOW_MASK) << 1;
        int lo = p & LOW_MASK;
        sv[(hi | lo) | STRIDE] = out_hi[p];
    }
}
#endif // TN4AD_B19_U2_PAIR_READ_HIGH_JET

#if TN4AD_B16_U2_PAIR_JET
template<int W>
static void apply_u2_jet_wire_pair(cx_t sv[1024], cx_t u00, cx_t u01, cx_t u10, cx_t u11) {
    #pragma HLS INLINE off
    static_assert(W >= 0 && W < 10, "jet U2 wire out of range");
    if constexpr (W < 4) {
        constexpr int HALF = 512;
        constexpr int STRIDE = 1 << W;
        constexpr int LOW_MASK = STRIDE - 1;
        cx_t in_lo[HALF], in_hi[HALF], out_lo[HALF], out_hi[HALF];
        #pragma HLS BIND_STORAGE variable=in_lo  type=ram_2p impl=bram
        #pragma HLS BIND_STORAGE variable=in_hi  type=ram_2p impl=bram
        #pragma HLS BIND_STORAGE variable=out_lo type=ram_2p impl=bram
        #pragma HLS BIND_STORAGE variable=out_hi type=ram_2p impl=bram

        READ_U2_JET_PAIR: for (int p = 0; p < HALF; ++p) {
            #pragma HLS PIPELINE II=1
            int hi = (p & ~LOW_MASK) << 1;
            int lo = p & LOW_MASK;
            int idx_lo = hi | lo;
            in_lo[p] = sv[idx_lo];
            in_hi[p] = sv[idx_lo | STRIDE];
        }
        GATE_U2_JET_PAIR: for (int p = 0; p < HALF; ++p) {
            #pragma HLS PIPELINE II=1
            cx_t a = in_lo[p];
            cx_t b = in_hi[p];
            mul_t u00a_re = u00.re * a.re - u00.im * a.im;
            mul_t u00a_im = u00.re * a.im + u00.im * a.re;
            mul_t u01b_re = u01.re * b.re - u01.im * b.im;
            mul_t u01b_im = u01.re * b.im + u01.im * b.re;
            mul_t u10a_re = u10.re * a.re - u10.im * a.im;
            mul_t u10a_im = u10.re * a.im + u10.im * a.re;
            mul_t u11b_re = u11.re * b.re - u11.im * b.im;
            mul_t u11b_im = u11.re * b.im + u11.im * b.re;
            #pragma HLS BIND_OP variable=u00a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u00a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u01b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u01b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u10a_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u10a_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u11b_re op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            #pragma HLS BIND_OP variable=u11b_im op=mul impl=dsp latency=TN4AD_MUL_LATENCY
            cx_t ap, bp;
            ap.re = u00a_re + u01b_re;
            ap.im = u00a_im + u01b_im;
            bp.re = u10a_re + u11b_re;
            bp.im = u10a_im + u11b_im;
            out_lo[p] = ap;
            out_hi[p] = bp;
        }
        WRITE_U2_JET_PAIR: for (int p = 0; p < HALF; ++p) {
            #pragma HLS PIPELINE II=1
            int hi = (p & ~LOW_MASK) << 1;
            int lo = p & LOW_MASK;
            int idx_lo = hi | lo;
            sv[idx_lo] = out_lo[p];
            sv[idx_lo | STRIDE] = out_hi[p];
        }
    } else {
#if TN4AD_B19_U2_PAIR_READ_HIGH_JET
        apply_u2_jet_wire_pair_read_high<W>(sv, u00, u01, u10, u11);
#elif TN4AD_B17_U2_CONST_HIGH_JET
        apply_u2_jet_wire_const_high<W>(sv, u00, u01, u10, u11);
#else
        apply_u2<10>(sv, W, u00, u01, u10, u11);
#endif
    }
}
#endif // TN4AD_B16_U2_PAIR_JET


#if 0  // Phase 4: dead in jet_split (only run_jet_block called this; run_jet_block is #if 0).
static void apply_u2_jet_layer(
    cx_t sv[1024],
    const cx_t u00[10], const cx_t u01[10], const cx_t u10[10], const cx_t u11[10]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=sv cyclic factor=16
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete

#if TN4AD_B16_U2_PAIR_JET
    apply_u2_jet_wire_pair<0>(sv, u00[0], u01[0], u10[0], u11[0]);
    apply_u2_jet_wire_pair<1>(sv, u00[1], u01[1], u10[1], u11[1]);
    apply_u2_jet_wire_pair<2>(sv, u00[2], u01[2], u10[2], u11[2]);
    apply_u2_jet_wire_pair<3>(sv, u00[3], u01[3], u10[3], u11[3]);
    apply_u2_jet_wire_pair<4>(sv, u00[4], u01[4], u10[4], u11[4]);
    apply_u2_jet_wire_pair<5>(sv, u00[5], u01[5], u10[5], u11[5]);
    apply_u2_jet_wire_pair<6>(sv, u00[6], u01[6], u10[6], u11[6]);
    apply_u2_jet_wire_pair<7>(sv, u00[7], u01[7], u10[7], u11[7]);
    apply_u2_jet_wire_pair<8>(sv, u00[8], u01[8], u10[8], u11[8]);
    apply_u2_jet_wire_pair<9>(sv, u00[9], u01[9], u10[9], u11[9]);
#elif TN4AD_B15_U2_INPLACE_JET
    apply_u2_jet_wire<0>(sv, u00[0], u01[0], u10[0], u11[0]);
    apply_u2_jet_wire<1>(sv, u00[1], u01[1], u10[1], u11[1]);
    apply_u2_jet_wire<2>(sv, u00[2], u01[2], u10[2], u11[2]);
    apply_u2_jet_wire<3>(sv, u00[3], u01[3], u10[3], u11[3]);
    apply_u2_jet_wire<4>(sv, u00[4], u01[4], u10[4], u11[4]);
    apply_u2_jet_wire<5>(sv, u00[5], u01[5], u10[5], u11[5]);
    apply_u2_jet_wire<6>(sv, u00[6], u01[6], u10[6], u11[6]);
    apply_u2_jet_wire<7>(sv, u00[7], u01[7], u10[7], u11[7]);
    apply_u2_jet_wire<8>(sv, u00[8], u01[8], u10[8], u11[8]);
    apply_u2_jet_wire<9>(sv, u00[9], u01[9], u10[9], u11[9]);
#else
    APPLY_U1_JET: for (int k = 0; k < 10; ++k) {
        apply_u2<10>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }
#endif
}
#endif  // Phase 4: end of apply_u2_jet_layer (#if 0).

// ========================== Measurement ==========================
// Batch 2 removed the dense templated measure_expZ<NQ> — MET measures
// <Z> = |a|² - |b|² directly off the 1-qubit (a,b), and ele/mu/jet use the
// fused 2-trash / 4-trash helpers below (single-scan over the statevector).

// L2: Fused 2-trash measurement (ele/mu blocks). Bit-equivalent to two
// independent measure_expZ calls — same per-amplitude p, same accumulation
// order — but a single scan over sv[] instead of two.
template<int NQ, int W0, int W1>
static void measure_2trash_fused(const cx_t sv[1 << NQ], qae_t out_exc[2]) {
#if TN4AD_B20_INLINE_2Q_MEASURE
    #pragma HLS INLINE
#else
    #pragma HLS INLINE off
#endif
    constexpr int DIM  = 1 << NQ;
    constexpr int BIT0 = 1 << W0;
    constexpr int BIT1 = 1 << W1;

#if TN4AD_B15_DIRECT_EXC_MEASURE_2Q
    // NQ=4 hand-unrolled tree (DIM=16) — original Batch 15 path for ele/mu.
    if constexpr (NQ == 4) {
        mul_t term0[DIM];
        mul_t term1[DIM];
        #pragma HLS ARRAY_PARTITION variable=term0 complete
        #pragma HLS ARRAY_PARTITION variable=term1 complete
        MEAS_2TRASH_DIRECT_TERMS: for (int i = 0; i < DIM; ++i) {
            #pragma HLS UNROLL
            mul_t p = sv[i].re * sv[i].re + sv[i].im * sv[i].im;
            term0[i] = (i & BIT0) ? p : mul_t(0);
            term1[i] = (i & BIT1) ? p : mul_t(0);
        }
        mul_t s0_0 = term0[0]  + term0[1];  mul_t s1_0 = term1[0]  + term1[1];
        mul_t s0_1 = term0[2]  + term0[3];  mul_t s1_1 = term1[2]  + term1[3];
        mul_t s0_2 = term0[4]  + term0[5];  mul_t s1_2 = term1[4]  + term1[5];
        mul_t s0_3 = term0[6]  + term0[7];  mul_t s1_3 = term1[6]  + term1[7];
        mul_t s0_4 = term0[8]  + term0[9];  mul_t s1_4 = term1[8]  + term1[9];
        mul_t s0_5 = term0[10] + term0[11]; mul_t s1_5 = term1[10] + term1[11];
        mul_t s0_6 = term0[12] + term0[13]; mul_t s1_6 = term1[12] + term1[13];
        mul_t s0_7 = term0[14] + term0[15]; mul_t s1_7 = term1[14] + term1[15];
        mul_t t0_0 = s0_0 + s0_1; mul_t t1_0 = s1_0 + s1_1;
        mul_t t0_1 = s0_2 + s0_3; mul_t t1_1 = s1_2 + s1_3;
        mul_t t0_2 = s0_4 + s0_5; mul_t t1_2 = s1_4 + s1_5;
        mul_t t0_3 = s0_6 + s0_7; mul_t t1_3 = s1_6 + s1_7;
        mul_t u0_0 = t0_0 + t0_1; mul_t u1_0 = t1_0 + t1_1;
        mul_t u0_1 = t0_2 + t0_3; mul_t u1_1 = t1_2 + t1_3;
        out_exc[0] = u0_0 + u0_1;
        out_exc[1] = u1_0 + u1_1;
        return;
    }
#if TN4AD_B15_DIRECT_EXC_MEASURE_5Q
    // NQ=5 (jet0/jet1) — DIM=32 balanced add-tree (32→16→8→4→2→1).
    // Bit-equivalent to the B6_2 loop because mul_t (TRN+WRAP, no rounding)
    // additions are associative and commutative — the SUM is order-independent.
    // The direct path computes  exc = Σ_{i: bit set} |amp|² = P(trash=1).
    if constexpr (NQ == 5) {
        mul_t term0[32];
        mul_t term1[32];
        #pragma HLS ARRAY_PARTITION variable=term0 complete
        #pragma HLS ARRAY_PARTITION variable=term1 complete
        MEAS_5Q_TERMS: for (int i = 0; i < 32; ++i) {
            #pragma HLS UNROLL
            mul_t p = sv[i].re * sv[i].re + sv[i].im * sv[i].im;
            term0[i] = (i & BIT0) ? p : mul_t(0);
            term1[i] = (i & BIT1) ? p : mul_t(0);
        }
        mul_t l1_0[16], l1_1[16];
        #pragma HLS ARRAY_PARTITION variable=l1_0 complete
        #pragma HLS ARRAY_PARTITION variable=l1_1 complete
        MEAS_5Q_L1: for (int i = 0; i < 16; ++i) {
            #pragma HLS UNROLL
            l1_0[i] = term0[2*i] + term0[2*i + 1];
            l1_1[i] = term1[2*i] + term1[2*i + 1];
        }
        mul_t l2_0[8], l2_1[8];
        #pragma HLS ARRAY_PARTITION variable=l2_0 complete
        #pragma HLS ARRAY_PARTITION variable=l2_1 complete
        MEAS_5Q_L2: for (int i = 0; i < 8; ++i) {
            #pragma HLS UNROLL
            l2_0[i] = l1_0[2*i] + l1_0[2*i + 1];
            l2_1[i] = l1_1[2*i] + l1_1[2*i + 1];
        }
        mul_t l3_0[4], l3_1[4];
        #pragma HLS ARRAY_PARTITION variable=l3_0 complete
        #pragma HLS ARRAY_PARTITION variable=l3_1 complete
        MEAS_5Q_L3: for (int i = 0; i < 4; ++i) {
            #pragma HLS UNROLL
            l3_0[i] = l2_0[2*i] + l2_0[2*i + 1];
            l3_1[i] = l2_1[2*i] + l2_1[2*i + 1];
        }
        mul_t l4_0_0 = l3_0[0] + l3_0[1];
        mul_t l4_0_1 = l3_0[2] + l3_0[3];
        mul_t l4_1_0 = l3_1[0] + l3_1[1];
        mul_t l4_1_1 = l3_1[2] + l3_1[3];
        out_exc[0] = l4_0_0 + l4_0_1;
        out_exc[1] = l4_1_0 + l4_1_1;
        return;
    }
#endif
#endif
#if TN4AD_B6_2
    mul_t prob[DIM];
    #pragma HLS ARRAY_PARTITION variable=prob complete
    MEAS_2TRASH_PROB: for (int i = 0; i < DIM; ++i) {
        #pragma HLS PIPELINE II=1
        prob[i] = (sv[i].re * sv[i].re + sv[i].im * sv[i].im) >> 1;
    }
    mul_t z0 = 0, z1 = 0;
    MEAS_2TRASH_ACCUM: for (int i = 0; i < DIM; ++i) {
        #pragma HLS PIPELINE II=1
        mul_t p = prob[i];
        if (i & BIT0) z0 -= p; else z0 += p;
        if (i & BIT1) z1 -= p; else z1 += p;
    }
#else
    mul_t z0 = 0, z1 = 0;
    MEAS_2TRASH: for (int i = 0; i < DIM; ++i) {
        #pragma HLS PIPELINE II=1
        mul_t p = sv[i].re * sv[i].re + sv[i].im * sv[i].im;
        if (i & BIT0) z0 -= p; else z0 += p;
        if (i & BIT1) z1 -= p; else z1 += p;
    }
#endif
    out_exc[0] = qae_t(0.5) - z0;
    out_exc[1] = qae_t(0.5) - z1;
}

#if 0  // Phase 4: dead in jet_split (jet0/jet1 use measure_2trash_fused<5,3,4>).
// L1: Fused 4-trash measurement for the jet block. Saves ~3x 1024-state
// scans vs four independent measure_expZ calls; still bit-equivalent
// (per-amplitude p computed once, accumulation order matches).
static void measure_4trash_fused_jet(const cx_t sv[1024], qae_t out_exc[4]) {
    #pragma HLS INLINE off
    constexpr int BIT6 = 1 << 6;
    constexpr int BIT7 = 1 << 7;
    constexpr int BIT8 = 1 << 8;
    constexpr int BIT9 = 1 << 9;

#if TN4AD_B15_DIRECT_EXC_MEASURE_JET
    mul_t a6[16], a7[16], a8[16], a9[16];
    #pragma HLS ARRAY_PARTITION variable=a6 complete
    #pragma HLS ARRAY_PARTITION variable=a7 complete
    #pragma HLS ARRAY_PARTITION variable=a8 complete
    #pragma HLS ARRAY_PARTITION variable=a9 complete
    INIT_MEAS4_LANES: for (int lane = 0; lane < 16; ++lane) {
        #pragma HLS UNROLL
        a6[lane] = 0; a7[lane] = 0; a8[lane] = 0; a9[lane] = 0;
    }
    MEAS_4TRASH_JET_DIRECT: for (int i = 0; i < 1024; ++i) {
        #pragma HLS PIPELINE II=1
        int lane = i & 15;
        mul_t p = sv[i].re * sv[i].re + sv[i].im * sv[i].im;
        if (i & BIT6) a6[lane] += p;
        if (i & BIT7) a7[lane] += p;
        if (i & BIT8) a8[lane] += p;
        if (i & BIT9) a9[lane] += p;
    }
    mul_t s6 = 0, s7 = 0, s8 = 0, s9 = 0;
    REDUCE_MEAS4_LANES: for (int lane = 0; lane < 16; ++lane) {
        #pragma HLS UNROLL
        s6 += a6[lane]; s7 += a7[lane]; s8 += a8[lane]; s9 += a9[lane];
    }
    out_exc[0] = s6;
    out_exc[1] = s7;
    out_exc[2] = s8;
    out_exc[3] = s9;
#else
#if TN4AD_B6_2
    mul_t prob[1024];
    #pragma HLS BIND_STORAGE variable=prob type=ram_2p impl=bram
    MEAS_4TRASH_JET_PROB: for (int i = 0; i < 1024; ++i) {
        #pragma HLS PIPELINE II=1
        prob[i] = (sv[i].re * sv[i].re + sv[i].im * sv[i].im) >> 1;
    }
    mul_t z6 = 0, z7 = 0, z8 = 0, z9 = 0;
    MEAS_4TRASH_JET_ACCUM: for (int i = 0; i < 1024; ++i) {
        #pragma HLS PIPELINE II=1
        mul_t p = prob[i];
        if (i & BIT6) z6 -= p; else z6 += p;
        if (i & BIT7) z7 -= p; else z7 += p;
        if (i & BIT8) z8 -= p; else z8 += p;
        if (i & BIT9) z9 -= p; else z9 += p;
    }
#else
    mul_t z6 = 0, z7 = 0, z8 = 0, z9 = 0;
    MEAS_4TRASH_JET: for (int i = 0; i < 1024; ++i) {
        #pragma HLS PIPELINE II=1
        mul_t p = sv[i].re * sv[i].re + sv[i].im * sv[i].im;
        if (i & BIT6) z6 -= p; else z6 += p;
        if (i & BIT7) z7 -= p; else z7 += p;
        if (i & BIT8) z8 -= p; else z8 += p;
        if (i & BIT9) z9 -= p; else z9 += p;
    }
#endif
    out_exc[0] = qae_t(0.5) - z6;
    out_exc[1] = qae_t(0.5) - z7;
    out_exc[2] = qae_t(0.5) - z8;
    out_exc[3] = qae_t(0.5) - z9;
#endif
}
#endif  // Phase 4: end of measure_4trash_fused_jet (#if 0).

// ========================== Batch 2: fused local-stack helpers ==========================
// (replaces the old per-gate encode_block / trainable_layer)
//
// The old pipeline did every encode and trainable rotation as a separate full
// 2^NQ-statevector pass. For the jet block (NQ=10) the first depth layer
// alone was 80 such passes (~206k cycles). Batch 2 collapses those into:
//
//   compute_first_stack_with_eta  — per wire, evolve a 2-amplitude state
//                                   through E*E*T0 (8 cheap 2-amp updates,
//                                   not 8 full 1024-amp passes).
//   init_product_state            — tensor-product the NQ single-qubit
//                                   columns into the full 2^NQ statevector.
//                                   One II=1 pass over 2^NQ amplitudes.
//   compute_second_stack_with_eta — per wire, compose the full 2x2 U1_k
//                                   matrix from E*T1 by applying each gate
//                                   to both columns of a 2x2 (cheap, ~5
//                                   gates × 2 columns of 2-amp updates).
//
// Then apply_u2 consumes U1_k in ONE 2^NQ pass per wire (vs 5 separate
// gates). Trig values are computed once per data/weight angle inside each
// helper (L10 fold-in).

// L7 helper: tensor-product NQ single-qubit columns into the 2^NQ statevector.
//
//   sv[i] = product over k of  (bit k of i ? beta[k] : alpha[k])
//
// Outer loop II=1 — one new amplitude starts every cycle. Inner loop fully
// unrolled into an NQ-deep complex-multiply chain. Total latency ~ 2^NQ +
// (NQ * complex-mult depth). For jet NQ=10: ~1024 + ~36 ≈ 1060 cycles vs
// ~80 * 2584 ≈ 206k cycles for the old per-gate first stack.
#if TN4AD_B22_INIT_4Q_TREE
static void init_product_state_4_tree(cx_t sv[16], const cx_t alpha[4], const cx_t beta[4]) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta complete
    #pragma HLS ARRAY_PARTITION variable=sv complete

    mul_t p01_re[4], p01_im[4], p23_re[4], p23_im[4];
    #pragma HLS ARRAY_PARTITION variable=p01_re complete
    #pragma HLS ARRAY_PARTITION variable=p01_im complete
    #pragma HLS ARRAY_PARTITION variable=p23_re complete
    #pragma HLS ARRAY_PARTITION variable=p23_im complete

    INIT4_PAIR01: for (int i = 0; i < 4; ++i) {
        #pragma HLS UNROLL
        cx_t f0 = (i & 1) ? beta[0] : alpha[0];
        cx_t f1 = (i & 2) ? beta[1] : alpha[1];
        p01_re[i] = mul_t(f0.re) * f1.re - mul_t(f0.im) * f1.im;
        p01_im[i] = mul_t(f0.re) * f1.im + mul_t(f0.im) * f1.re;
    }
    INIT4_PAIR23: for (int i = 0; i < 4; ++i) {
        #pragma HLS UNROLL
        cx_t f2 = (i & 1) ? beta[2] : alpha[2];
        cx_t f3 = (i & 2) ? beta[3] : alpha[3];
        p23_re[i] = mul_t(f2.re) * f3.re - mul_t(f2.im) * f3.im;
        p23_im[i] = mul_t(f2.re) * f3.im + mul_t(f2.im) * f3.re;
    }
    INIT4_OUT: for (int i = 0; i < 16; ++i) {
        #pragma HLS PIPELINE II=1
        int lo = i & 3;
        int hi = (i >> 2) & 3;
        mul_t ar = p01_re[lo];
        mul_t ai = p01_im[lo];
        mul_t br = p23_re[hi];
        mul_t bi = p23_im[hi];
        sv[i].re = ar * br - ai * bi;
        sv[i].im = ar * bi + ai * br;
    }
}
#endif // TN4AD_B22_INIT_4Q_TREE

#if TN4AD_B22_INIT_5Q_TREE
// NQ=5 tensor-product tree, mirror of init_product_state_4_tree:
//   1. Precompute p01[4]   = product over wires (0,1)        (UNROLLED — 1 cyc)
//   2. Precompute p23[4]   = product over wires (2,3)        (UNROLLED — 1 cyc)
//   3. INIT5_OUT loop:    sv[i] = (p01[lo] * p23[mid]) * f4  (PIPELINE II=1, 32 amps)
//        where lo  = i & 3, mid = (i>>2) & 3, top = (i>>4) & 1, f4 = top ? beta[4] : alpha[4]
// In-pipeline chain depth = 2 complex multiplies (vs 5 for the generic NQ=5
// path), so the 32-amp OUT loop drains in ~32 + chain instead of ~32 + 5*chain.
static void init_product_state_5_tree(cx_t sv[32], const cx_t alpha[5], const cx_t beta[5]) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta complete
    #pragma HLS ARRAY_PARTITION variable=sv complete

    mul_t p01_re[4], p01_im[4], p23_re[4], p23_im[4];
    #pragma HLS ARRAY_PARTITION variable=p01_re complete
    #pragma HLS ARRAY_PARTITION variable=p01_im complete
    #pragma HLS ARRAY_PARTITION variable=p23_re complete
    #pragma HLS ARRAY_PARTITION variable=p23_im complete

    INIT5_PAIR01: for (int i = 0; i < 4; ++i) {
        #pragma HLS UNROLL
        cx_t f0 = (i & 1) ? beta[0] : alpha[0];
        cx_t f1 = (i & 2) ? beta[1] : alpha[1];
        p01_re[i] = mul_t(f0.re) * f1.re - mul_t(f0.im) * f1.im;
        p01_im[i] = mul_t(f0.re) * f1.im + mul_t(f0.im) * f1.re;
    }
    INIT5_PAIR23: for (int i = 0; i < 4; ++i) {
        #pragma HLS UNROLL
        cx_t f2 = (i & 1) ? beta[2] : alpha[2];
        cx_t f3 = (i & 2) ? beta[3] : alpha[3];
        p23_re[i] = mul_t(f2.re) * f3.re - mul_t(f2.im) * f3.im;
        p23_im[i] = mul_t(f2.re) * f3.im + mul_t(f2.im) * f3.re;
    }
    INIT5_OUT: for (int i = 0; i < 32; ++i) {
        #pragma HLS UNROLL
        int lo  = i & 3;
        int mid = (i >> 2) & 3;
        int top = (i >> 4) & 1;
        // Combine the two pair products first.
        mul_t pl_re = p01_re[lo] * p23_re[mid] - p01_im[lo] * p23_im[mid];
        mul_t pl_im = p01_re[lo] * p23_im[mid] + p01_im[lo] * p23_re[mid];
        // Multiply by the wire-4 factor (alpha or beta) — last cmult, boundary
        // cast to qae_t on the sv assignment.
        cx_t f4 = top ? beta[4] : alpha[4];
        sv[i].re = pl_re * mul_t(f4.re) - pl_im * mul_t(f4.im);
        sv[i].im = pl_re * mul_t(f4.im) + pl_im * mul_t(f4.re);
    }
}
#endif // TN4AD_B22_INIT_5Q_TREE

template<int NQ>
static void init_product_state(cx_t sv[1 << NQ],
                               const cx_t alpha[NQ], const cx_t beta[NQ]) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    constexpr int DIM = 1 << NQ;
    INIT_PRODUCT_OUTER: for (int i = 0; i < DIM; ++i) {
        #pragma HLS PIPELINE II=1
        // Step 5: keep the NQ-deep complex-mult chain in mul_t to avoid
        // AP_RND+AP_SAT hardware on every step. NQ=10 means 9 sequential
        // complex mults; in qae_t each one inserted rounding logic that
        // built up on the critical path. The boundary cast to qae_t happens
        // when writing sv[i].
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

// L7 + L10: compute the per-wire (alpha, beta) = column 0 of U0_k for one
// block — i.e., the single-qubit state produced by the first (and only,
// for qae) local stack E_k(data) * T0_k(weights). 4 gate applications
// per wire, all on a 2-amplitude state (not 2^NQ).
//
// qae simplification vs the previous qae_jet_split kernel:
//   * NO data re-upload between layers (encode is called only once)
//   * Trainable layer has only RX(w[0,k,0]) per wire (NROT=1, no RZ)
// Net: 4 gates per wire (RX(eta), RY(pt), RZ(phi), RX(w0)) vs the old 8.
template<int NQ>
static void compute_first_stack_with_eta(
    const qae_t pt[NQ], const qae_t eta[NQ], const qae_t phi[NQ],
    const qae_t* w,
    const double* w_c, const double* w_s,    // precomputed cos(w/2), sin(w/2) per wire
    cx_t alpha[NQ], cx_t beta[NQ]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    (void)w;  // legacy buffer; trainable angle now sourced from precomputed w_c/w_s
    FIRST_STACK_WIRES: for (int k = 0; k < NQ; ++k) {
        // PIPELINE II=1 — per-wire chain has no inter-iteration dep so HLS
        // overlaps iterations into one trig-pipeline depth + (NQ−1) fill.
        // (UNROLL was tested: triples LUT, 76 II violations, slower latency.)
        #pragma HLS PIPELINE II=1
        mul_t a_re = mul_t(1), a_im = mul_t(0);
        mul_t b_re = mul_t(0), b_im = mul_t(0);
        qae_t c, s;
        // Initial encode (only — no per-layer re-upload): RX(eta), RY(pt), RZ(phi)
        get_cs(eta[k], c, s); apply_rx_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
        get_cs(pt[k],  c, s); apply_ry_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
        get_cs(phi[k], c, s); apply_rz_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
        // Trainable d=0 RX — precomputed from compile-time-known weight.
        c = qae_t(w_c[k]); s = qae_t(w_s[k]);
        apply_rx_1q_t<mul_t>(a_re, a_im, b_re, b_im, c, s);
        alpha[k].re = a_re; alpha[k].im = a_im;
        beta[k].re  = b_re; beta[k].im  = b_im;
    }
}

// L8 + L10: compose the per-wire full 2x2 U1_k matrix for the second local
// stack — E_k(data) * T1_k(weights), 5 gates per wire. Each gate is applied
// to BOTH columns of a 2x2 matrix initialised to identity, which is exactly
// what "compose into a 2x2 unitary" reduces to. apply_u2 then consumes U1_k.
template<int NQ>
static void compute_second_stack_with_eta(
    const qae_t pt[NQ], const qae_t eta[NQ], const qae_t phi[NQ],
    const qae_t* w,
    cx_t u00[NQ], cx_t u01[NQ], cx_t u10[NQ], cx_t u11[NQ]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete
    SECOND_STACK_WIRES: for (int k = 0; k < NQ; ++k) {
        // Phase-1 latency tweak: PIPELINE II=1, same reasoning as
        // FIRST_STACK_WIRES above — independent per-wire chains, win bounded
        // by TN4AD_GET_CS_LIMIT.
        #pragma HLS PIPELINE II=1
        // Step 5 extension: keep the 5-gate × 2-column composition in mul_t.
        // 8 scalar mul_t values represent the 2x2 matrix (m_ij with .re/.im).
        // Boundary cast to qae_t happens when writing the U1_k arrays below.
        mul_t m00_re = mul_t(1), m00_im = mul_t(0);     // start from identity
        mul_t m01_re = mul_t(0), m01_im = mul_t(0);
        mul_t m10_re = mul_t(0), m10_im = mul_t(0);
        mul_t m11_re = mul_t(1), m11_im = mul_t(0);
        qae_t c, s;
        // d=1 encode (re-upload) — apply gate to both columns.
        get_cs(eta[k], c, s);
        apply_rx_1q_t<mul_t>(m00_re, m00_im, m10_re, m10_im, c, s);
        apply_rx_1q_t<mul_t>(m01_re, m01_im, m11_re, m11_im, c, s);
        get_cs(pt[k], c, s);
        apply_ry_1q_t<mul_t>(m00_re, m00_im, m10_re, m10_im, c, s);
        apply_ry_1q_t<mul_t>(m01_re, m01_im, m11_re, m11_im, c, s);
        get_cs(phi[k], c, s);
        apply_rz_1q_t<mul_t>(m00_re, m00_im, m10_re, m10_im, c, s);
        apply_rz_1q_t<mul_t>(m01_re, m01_im, m11_re, m11_im, c, s);
        // d=1 trainable: RX(w[1,k,0]), RZ(w[1,k,1])
        get_cs(w[(1 * NQ + k) * QAE_NROT + 0], c, s);
        apply_rx_1q_t<mul_t>(m00_re, m00_im, m10_re, m10_im, c, s);
        apply_rx_1q_t<mul_t>(m01_re, m01_im, m11_re, m11_im, c, s);
        get_cs(w[(1 * NQ + k) * QAE_NROT + 1], c, s);
        apply_rz_1q_t<mul_t>(m00_re, m00_im, m10_re, m10_im, c, s);
        apply_rz_1q_t<mul_t>(m01_re, m01_im, m11_re, m11_im, c, s);
        // Boundary cast: mul_t -> qae_t on assignment to cx_t members.
        u00[k].re = m00_re; u00[k].im = m00_im;
        u01[k].re = m01_re; u01[k].im = m01_im;
        u10[k].re = m10_re; u10[k].im = m10_im;
        u11[k].re = m11_re; u11[k].im = m11_im;
    }
}

// CRX(π/2 + δ) RING entangler: control=k, target=(k+1) mod NQ for k = 0..NQ-1.
// Same c, s for every CRX in this block (delta is per-block, not per-edge).
// CRX gates do NOT commute (unlike CRZ), so order matters — we apply them
// in the same k=0..NQ-1 sequence as the reference.
//
// Two implementations selected at compile time:
//   T2 = 1 (default, Batch 3): one shared apply_crx_sparse_shared instance
//        per NQ — runtime (control, target) chosen by the loop. HLS allocates
//        ONE hardware instance and reuses it across all NQ ring edges.
//   T2 = 0: constexpr-if dispatch to N template-specialized apply_crx_sparse
//        instances (Batch 2 behaviour — let HLS choose whether to share or
//        replicate; in practice it replicated, hence the LUT explosion).
template<int NQ>
void entangler_layer(cx_t sv[1 << NQ], qae_t c, qae_t s) {
    // qae: take precomputed (c, s) instead of δ to skip the runtime
    // get_cs (saves ~20 cyc per entangler call — δ is a static-const weight).
    #pragma HLS INLINE off

    static_assert(NQ == 4 || NQ == 5,
                  "entangler_layer only used for NQ=4 (ele/mu) and NQ=5 (jet0/jet1) in jet_split");

#if TN4AD_B18_CRX_PAIR_LOW_JET
    if constexpr (NQ == 10) {
        apply_crx_jet_edge_pair<0, 0, 1>(sv, c, s);
        apply_crx_jet_edge_pair<1, 1, 2>(sv, c, s);
        apply_crx_jet_edge_pair<2, 2, 3>(sv, c, s);
        apply_crx_jet_edge_pair<3, 3, 4>(sv, c, s);
        apply_crx_jet_edge_pair<4, 4, 5>(sv, c, s);
        apply_crx_jet_edge_pair<5, 5, 6>(sv, c, s);
        apply_crx_jet_edge_pair<6, 6, 7>(sv, c, s);
        apply_crx_jet_edge_pair<7, 7, 8>(sv, c, s);
        apply_crx_jet_edge_pair<8, 8, 9>(sv, c, s);
        apply_crx_jet_edge_pair<9, 9, 0>(sv, c, s);
    } else
#elif TN4AD_B15_CRX_INPLACE_JET
    if constexpr (NQ == 10) {
        apply_crx_jet_edge<0, 0, 1>(sv, c, s);
        apply_crx_jet_edge<1, 1, 2>(sv, c, s);
        apply_crx_jet_edge<2, 2, 3>(sv, c, s);
        apply_crx_jet_edge<3, 3, 4>(sv, c, s);
        apply_crx_jet_edge<4, 4, 5>(sv, c, s);
        apply_crx_jet_edge<5, 5, 6>(sv, c, s);
        apply_crx_jet_edge<6, 6, 7>(sv, c, s);
        apply_crx_jet_edge<7, 7, 8>(sv, c, s);
        apply_crx_jet_edge<8, 8, 9>(sv, c, s);
        apply_crx_jet_edge<9, 9, 0>(sv, c, s);
    } else
#endif
    {
#if TN4AD_T2
        // qae lat-aggressive: UNROLL the ring (NQ replicated CRX engines).
        // sv RAW dep still serializes execution but per-edge hardware lets HLS
        // overlap pipeline stages — saves ~20 cyc on the 5q entangler vs the
        // ALLOC=1 / PIPELINE off configuration. Requires LUT headroom (~+5%).
        ENTANGLER_RING: for (int k = 0; k < NQ; ++k) {
            #pragma HLS UNROLL
            apply_crx_sparse_shared<NQ>(sv, k, c, s);
        }
#else
        if constexpr (NQ == 4) {
            apply_crx_sparse<4, 0, 1>(sv, c, s);
            apply_crx_sparse<4, 1, 2>(sv, c, s);
            apply_crx_sparse<4, 2, 3>(sv, c, s);
            apply_crx_sparse<4, 3, 0>(sv, c, s);
        } else if constexpr (NQ == 5) {
            apply_crx_sparse<5, 0, 1>(sv, c, s);
            apply_crx_sparse<5, 1, 2>(sv, c, s);
            apply_crx_sparse<5, 2, 3>(sv, c, s);
            apply_crx_sparse<5, 3, 4>(sv, c, s);
            apply_crx_sparse<5, 4, 0>(sv, c, s);
        }
#endif
    }
}

// ========================== Block circuits ==========================

// MET block: 1 qubit, no eta, no entangler / no δ, trash = {0}.
//
// Batch 2: with no entangler, the entire MET circuit is a single-qubit gate
// sequence applied to |0⟩. No 2-amplitude "statevector array" is needed —
// the whole thing collapses to chained 1-qubit gate updates on (a, b) and
// a direct <Z> = |a|² - |b|² measurement.
static void run_met_block(qae_t pt, qae_t phi, const qae_t met_w[QAE_MET_W_LEN],
                          qae_t out_exc[1]) {
    #pragma HLS INLINE off

    cx_t a, b;
    a.re = qae_t(1); a.im = qae_t(0);
    b.re = qae_t(0); b.im = qae_t(0);

    qae_t c, s;
    // qae MET block: initial encode (no eta — MET has no eta feature),
    // then the single d=0 trainable RX. NO per-layer data re-upload, NO
    // trainable RZ (NROT=1).
    //   RY(pt), RZ(phi), RX(met_w[0])
    get_cs(pt,  c, s); apply_ry_1q(a, b, c, s);
    get_cs(phi, c, s); apply_rz_1q(a, b, c, s);
    get_cs(met_w[0], c, s); apply_rx_1q(a, b, c, s);

    // <Z> on the only wire: |0> coeff |a|² minus |1> coeff |b|².
    // Batch 14: same multiply-elimination as the fused measurements —
    // shift z by 1 (free) and subtract from 0.5 instead of computing
    // 0.5 * (1 - z). Bit-equivalent within qae_t precision.
    qae_t z = a.re * a.re + a.im * a.im - b.re * b.re - b.im * b.im;
    out_exc[0] = qae_t(0.5) - (z >> 1);
}

// T4: Shared 4-qubit block runner.
//
// Electron and muon blocks have identical structure (4 qubits, trash {2,3},
// CRX ring entangler + δ, depth 2, ablation/hwe ansatz) — only the weight
// array and δ are different. With T4=1 (default), both blocks call this
// single function so HLS can allocate ONE hardware instance and call it
// twice. With T4=0, run_ele_block and run_mu_block each contain a full
// body (Batch 2 behaviour — HLS may replicate).
//
// Body is the qae depth-1 / no-re-upload sequence (4 stages, down from
// the qae_jet_split 7-stage L7+L8 body):
//   1. compute_first_stack: 4× single-qubit evolutions of (E×T0_RX_only).
//   2. init_product_state:  tensor-product into sv[16] in ONE II=1 pass.
//   3. entangler_layer:     ring CRX (Batch 1 sparse).
//   4. measure_2trash_fused: Batch 1 single-scan trash readout.
// Gone: compute_second_stack, APPLY_U1_4Q apply_u2 loop, second entangler_layer
// — depth=1 means there is no d=1 layer to compose or apply.
static void run_4q_block_core(
    const qae_t pt[4], const qae_t eta[4], const qae_t phi[4],
    const qae_t w[QAE_ELE_W_LEN],
    const double w_c[4], const double w_s[4],     // precomputed trainable RX cos/sin
    qae_t entangler_c, qae_t entangler_s,
    qae_t out_exc[2]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=pt complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    #pragma HLS ARRAY_PARTITION variable=w complete

    cx_t alpha[4], beta[4];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    compute_first_stack_with_eta<4>(pt, eta, phi, w, w_c, w_s, alpha, beta);

    cx_t sv[16];
    #pragma HLS ARRAY_PARTITION variable=sv complete
    #if TN4AD_B22_INIT_4Q_TREE
    init_product_state_4_tree(sv, alpha, beta);
#else
    init_product_state<4>(sv, alpha, beta);
#endif

    entangler_layer<4>(sv, entangler_c, entangler_s);

    measure_2trash_fused<4, 2, 3>(sv, out_exc);
}

#if TN4AD_B23_INTERNAL_DATAFLOW_5Q
// Step 5 (B23) helpers:
//  Process A: stages 1-3 → produces sv[] after the first entangler.
static void run_5q_sv_after_entangler0(
    const qae_t pt[5], const qae_t eta[5], const qae_t phi[5],
    const qae_t w[QAE_JET0_W_LEN], qae_t delta, cx_t sv[32]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=sv complete
    cx_t alpha[5], beta[5];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    compute_first_stack_with_eta<5>(pt, eta, phi, w, alpha, beta);
    init_product_state<5>(sv, alpha, beta);
    entangler_layer<5>(sv, delta);
}
//  Process B: stage 4 only — independent of sv[]; runs in parallel with A.
static void run_5q_second_stack(
    const qae_t pt[5], const qae_t eta[5], const qae_t phi[5],
    const qae_t w[QAE_JET0_W_LEN],
    cx_t u00[5], cx_t u01[5], cx_t u10[5], cx_t u11[5]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete
    compute_second_stack_with_eta<5>(pt, eta, phi, w, u00, u01, u10, u11);
}
#endif

// 5-qubit block kernel — identical structure to run_4q_block_core, used for
// jet0 and jet1 in the jet_split topology. Wires are 0..4 with trash = {3, 4}.
// State vector sv[32] partitioned complete; N_ACTIVE=8 in
// apply_crx_sparse_shared<5> stays in registers (same policy as NQ=4). No
// tree-init variant — the NQ=4 tree is wire-count-specific.
//
// qae depth-1 / no-re-upload 4-stage body (apply_u2 + second entangler
// gone; depth=1 means no d=1 to compose or apply):
//   1. compute_first_stack: 5× single-qubit evolutions of (E×T0_RX_only).
//   2. init_product_state:  tensor-product into sv[32] in ONE II=1 pass.
//   3. entangler_layer:     ring CRX with per-block delta.
//   4. measure_2trash_fused: single-scan trash readout for wires {3, 4}.
//
// The TN4AD_B27_PIPELINE_APPLY_U1_5Q and TN4AD_B23_INTERNAL_DATAFLOW_5Q knobs
// targeted the (now-removed) apply_u2 / compute_second_stack chain and are
// no-ops here. Knobs preserved in defines.h for compile compatibility only.
static void run_5q_block_core(
    const qae_t pt[5], const qae_t eta[5], const qae_t phi[5],
    const qae_t w[QAE_JET0_W_LEN],
    const double w_c[5], const double w_s[5],     // precomputed trainable RX cos/sin
    qae_t entangler_c, qae_t entangler_s,
    qae_t out_exc[2]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=pt complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    #pragma HLS ARRAY_PARTITION variable=w complete

    cx_t alpha[5], beta[5];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    compute_first_stack_with_eta<5>(pt, eta, phi, w, w_c, w_s, alpha, beta);

    cx_t sv[32];
    #pragma HLS ARRAY_PARTITION variable=sv complete
#if TN4AD_B22_INIT_5Q_TREE
    init_product_state_5_tree(sv, alpha, beta);
#else
    init_product_state<5>(sv, alpha, beta);
#endif

    entangler_layer<5>(sv, entangler_c, entangler_s);

    measure_2trash_fused<5, 3, 4>(sv, out_exc);
}

#if TN4AD_B4_1
// B4.1: REAL ele/mu sharing — a single dispatcher with exactly ONE call site
// to run_4q_block_core, called twice in a loop over (ele, mu). Batch 3's T4
// pattern had run_ele_block / run_mu_block as separate wrappers, which still
// produced two 111k-LUT modules in the Vitis report. With this pattern HLS
// sees ONE call site and (with the ALLOCATION pragma) allocates ONE physical
// 4q engine that is time-multiplexed across both blocks.
static void run_ele_mu_blocks_shared(
    const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const qae_t ele_w[QAE_ELE_W_LEN],
    const qae_t mu_w[QAE_MU_W_LEN],
    const qae_t delta_ele[1],
    const qae_t delta_mu[1],
    qae_t ele_exc[2],
    qae_t mu_exc[2]
) {
    #pragma HLS INLINE off
    #pragma HLS ALLOCATION function instances=run_4q_block_core limit=1

    // Local scratch reused across both blocks — single 4-wide buffer set.
    qae_t pt4[4], eta4[4], phi4[4], w4[QAE_ELE_W_LEN];
    qae_t out2[2];
    qae_t delta_local;
    #pragma HLS ARRAY_PARTITION variable=pt4  complete
    #pragma HLS ARRAY_PARTITION variable=eta4 complete
    #pragma HLS ARRAY_PARTITION variable=phi4 complete
    #pragma HLS ARRAY_PARTITION variable=w4   complete
    #pragma HLS ARRAY_PARTITION variable=out2 complete

    ELE_MU_LOOP: for (int blk = 0; blk < 2; ++blk) {
        // blk=0 → electron sites 1..4 ; blk=1 → muon sites 5..8
        int base_site = (blk == 0) ? 1 : 5;
        UNPACK_4Q: for (int i = 0; i < 4; ++i) {
            #pragma HLS UNROLL
            pt4[i]  = encoded_input[base_site + i][0];
            eta4[i] = encoded_input[base_site + i][1];
            phi4[i] = encoded_input[base_site + i][2];
        }
        COPY_W_4Q: for (int k = 0; k < QAE_ELE_W_LEN; ++k) {
            #pragma HLS UNROLL
            w4[k] = (blk == 0) ? ele_w[k] : mu_w[k];
        }
        // δ is a static-const weight — use precomputed cos/sin (skips a 20-cyc get_cs).
        qae_t c_local = (blk == 0) ? qae_t(QAE_DELTA_ELE_C) : qae_t(QAE_DELTA_MU_C);
        qae_t s_local = (blk == 0) ? qae_t(QAE_DELTA_ELE_S) : qae_t(QAE_DELTA_MU_S);
        const double* w_c_local = (blk == 0) ? QAE_ELE_W_C : QAE_MU_W_C;
        const double* w_s_local = (blk == 0) ? QAE_ELE_W_S : QAE_MU_W_S;
        (void)delta_local;

        // THE single shared call site.
        run_4q_block_core(pt4, eta4, phi4, w4, w_c_local, w_s_local,
                          c_local, s_local, out2);

        if (blk == 0) {
            ele_exc[0] = out2[0]; ele_exc[1] = out2[1];
        } else {
            mu_exc[0]  = out2[0]; mu_exc[1]  = out2[1];
        }
    }
}
#endif // TN4AD_B4_1

#if TN4AD_B4_1_JET
// jet_split twin of run_ele_mu_blocks_shared: one ALLOCATION-capped 5q engine
// time-multiplexed across jet0 and jet1. Bit-equivalent to two independent
// run_5q_block_core calls; saves ~50% of jet0/jet1 LUT/DSP/BRAM at the cost
// of ~1 5q-block-time of extra latency.
static void run_jet0_jet1_blocks_shared(
    const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const qae_t jet0_w[QAE_JET0_W_LEN],
    const qae_t jet1_w[QAE_JET1_W_LEN],
    const qae_t delta_jet0[1],
    const qae_t delta_jet1[1],
    qae_t jet0_exc[2],
    qae_t jet1_exc[2]
) {
    #pragma HLS INLINE off
    #pragma HLS ALLOCATION function instances=run_5q_block_core limit=1

    // Local scratch reused across both blocks — single 5-wide buffer set.
    // QAE_JET0_W_LEN == QAE_JET1_W_LEN == 20, so one weight buffer fits both.
    qae_t pt5[5], eta5[5], phi5[5], w5[QAE_JET0_W_LEN];
    qae_t out2[2];
    qae_t delta_local;
    #pragma HLS ARRAY_PARTITION variable=pt5  complete
    #pragma HLS ARRAY_PARTITION variable=eta5 complete
    #pragma HLS ARRAY_PARTITION variable=phi5 complete
    #pragma HLS ARRAY_PARTITION variable=w5   complete
    #pragma HLS ARRAY_PARTITION variable=out2 complete

    JET0_JET1_LOOP: for (int blk = 0; blk < 2; ++blk) {
        // blk=0 → jet0 sites 9..13 ; blk=1 → jet1 sites 14..18
        int base_site = (blk == 0) ? 9 : 14;
        UNPACK_5Q: for (int i = 0; i < 5; ++i) {
            #pragma HLS UNROLL
            pt5[i]  = encoded_input[base_site + i][0];
            eta5[i] = encoded_input[base_site + i][1];
            phi5[i] = encoded_input[base_site + i][2];
        }
        COPY_W_5Q: for (int k = 0; k < QAE_JET0_W_LEN; ++k) {
            #pragma HLS UNROLL
            w5[k] = (blk == 0) ? jet0_w[k] : jet1_w[k];
        }
        // δ is a static-const weight — use precomputed cos/sin (skips a 20-cyc get_cs).
        qae_t c_local = (blk == 0) ? qae_t(QAE_DELTA_JET0_C) : qae_t(QAE_DELTA_JET1_C);
        qae_t s_local = (blk == 0) ? qae_t(QAE_DELTA_JET0_S) : qae_t(QAE_DELTA_JET1_S);
        const double* w_c_local = (blk == 0) ? QAE_JET0_W_C : QAE_JET1_W_C;
        const double* w_s_local = (blk == 0) ? QAE_JET0_W_S : QAE_JET1_W_S;
        (void)delta_local;

        // THE single shared call site.
        run_5q_block_core(pt5, eta5, phi5, w5, w_c_local, w_s_local,
                          c_local, s_local, out2);

        if (blk == 0) {
            jet0_exc[0] = out2[0]; jet0_exc[1] = out2[1];
        } else {
            jet1_exc[0] = out2[0]; jet1_exc[1] = out2[1];
        }
    }
}
#endif // TN4AD_B4_1_JET

#if !TN4AD_B4_1
// Dead when B4_1=1 (shared ele/mu dispatcher routes directly to run_4q_block_core
// via run_ele_mu_blocks_shared). Wrapping the unused thunks here so HLS doesn't
// generate hardware for them in the shared-ele/mu config. ~1-3% SLR LUT save
// targeting U200 / B4_1=1 builds.

// Electron block: 4 qubits, trash = {2,3}, ring CRX entangler with δ_ele.
static void run_ele_block(
    const qae_t pt[4], const qae_t eta[4], const qae_t phi[4],
    const qae_t ele_w[QAE_ELE_W_LEN],
    const double ele_w_c[4], const double ele_w_s[4],
    qae_t entangler_c, qae_t entangler_s, qae_t out_exc[2]
) {
    #pragma HLS INLINE off
#if TN4AD_T4
    // T4: thin wrapper — share hardware with run_mu_block via run_4q_block_core.
    run_4q_block_core(pt, eta, phi, ele_w, ele_w_c, ele_w_s,
                      entangler_c, entangler_s, out_exc);
#else
    #pragma HLS ARRAY_PARTITION variable=pt complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    #pragma HLS ARRAY_PARTITION variable=ele_w complete

    cx_t alpha[4], beta[4];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    compute_first_stack_with_eta<4>(pt, eta, phi, ele_w, ele_w_c, ele_w_s, alpha, beta);

    cx_t sv[16];
    #pragma HLS ARRAY_PARTITION variable=sv complete
    #if TN4AD_B22_INIT_4Q_TREE
    init_product_state_4_tree(sv, alpha, beta);
#else
    init_product_state<4>(sv, alpha, beta);
#endif

    entangler_layer<4>(sv, entangler_c, entangler_s);

    cx_t u00[4], u01[4], u10[4], u11[4];
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete
    compute_second_stack_with_eta<4>(pt, eta, phi, ele_w, u00, u01, u10, u11);
    APPLY_U1_ELE: for (int k = 0; k < 4; ++k) {
        apply_u2<4>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }

    entangler_layer<4>(sv, entangler_c, entangler_s);

    measure_2trash_fused<4, 2, 3>(sv, out_exc);
#endif
}

// Muon block: 4 qubits (same topology as electron), δ_mu. See run_ele_block
// for a per-step explanation of the Batch 2 structure.
static void run_mu_block(
    const qae_t pt[4], const qae_t eta[4], const qae_t phi[4],
    const qae_t mu_w[QAE_MU_W_LEN],
    const double mu_w_c[4], const double mu_w_s[4],
    qae_t entangler_c, qae_t entangler_s, qae_t out_exc[2]
) {
    #pragma HLS INLINE off
#if TN4AD_T4
    // T4: thin wrapper — share hardware with run_ele_block via run_4q_block_core.
    run_4q_block_core(pt, eta, phi, mu_w, mu_w_c, mu_w_s,
                      entangler_c, entangler_s, out_exc);
#else
    #pragma HLS ARRAY_PARTITION variable=pt complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    #pragma HLS ARRAY_PARTITION variable=mu_w complete

    cx_t alpha[4], beta[4];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    compute_first_stack_with_eta<4>(pt, eta, phi, mu_w, mu_w_c, mu_w_s, alpha, beta);

    cx_t sv[16];
    #pragma HLS ARRAY_PARTITION variable=sv complete
    #if TN4AD_B22_INIT_4Q_TREE
    init_product_state_4_tree(sv, alpha, beta);
#else
    init_product_state<4>(sv, alpha, beta);
#endif

    entangler_layer<4>(sv, entangler_c, entangler_s);

    cx_t u00[4], u01[4], u10[4], u11[4];
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete
    compute_second_stack_with_eta<4>(pt, eta, phi, mu_w, u00, u01, u10, u11);
    APPLY_U1_MU: for (int k = 0; k < 4; ++k) {
        apply_u2<4>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }

    entangler_layer<4>(sv, entangler_c, entangler_s);

    measure_2trash_fused<4, 2, 3>(sv, out_exc);
#endif
}
#endif // !TN4AD_B4_1 (run_ele_block + run_mu_block thunks)

// Jet block: 10 qubits, trash = {6,7,8,9}, ring CRX entangler with δ_jet
// (10 CRX gates per layer including the wrap edge 9 → 0). This is the
// dominant latency block in the design — same Batch 2 structure as
// run_ele_block but on a 1024-amplitude statevector.
//
// Expected biggest wins here (relative to the old per-gate path):
//   - init_product_state replaces ~80 statevector passes (~206k cycles).
//   - apply_u2 × 10 in the second layer replaces 50 statevector passes
//     (~129k cycles).
//   - measure_4trash_fused_jet replaces 3 extra 1024-scans (~3k cycles).
#if 0  // Phase 4: dead in jet_split (replaced by 2× run_5q_block_core).
static void run_jet_block(
    const qae_t pt[10], const qae_t eta[10], const qae_t phi[10],
    const qae_t jet_w[QAE_JET_W_LEN], qae_t delta, qae_t out_exc[4]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=pt complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    #pragma HLS ARRAY_PARTITION variable=jet_w complete

    // L7: first local stack -> per-wire single-qubit columns
    cx_t alpha[10], beta[10];
    #pragma HLS ARRAY_PARTITION variable=alpha complete
    #pragma HLS ARRAY_PARTITION variable=beta  complete
    compute_first_stack_with_eta<10>(pt, eta, phi, jet_w, alpha, beta);

    // L7: tensor-product the 10 single-qubit columns into the 1024-amp sv.
    // The init pass itself is the only place the 1024 amplitudes are written
    // before the first entangler — replaces ~80 separate gate passes.
    cx_t sv[1024];
    #pragma HLS ARRAY_PARTITION variable=sv cyclic factor=16
    init_product_state<10>(sv, alpha, beta);

    // First entangler (Batch 1 sparse CRX ring, 10 edges including wrap 9→0).
    entangler_layer<10>(sv, delta);

    // L8: second local stack -> per-wire 2x2 U1_k matrices
    cx_t u00[10], u01[10], u10[10], u11[10];
    #pragma HLS ARRAY_PARTITION variable=u00 complete
    #pragma HLS ARRAY_PARTITION variable=u01 complete
    #pragma HLS ARRAY_PARTITION variable=u10 complete
    #pragma HLS ARRAY_PARTITION variable=u11 complete
    compute_second_stack_with_eta<10>(pt, eta, phi, jet_w, u00, u01, u10, u11);

    // L8: one U2 per wire; B23 isolates the ten-call U2 layer into its own FSM.
#if TN4AD_B23_SPLIT_JET_U2_STAGE
    apply_u2_jet_layer(sv, u00, u01, u10, u11);
#else
#if TN4AD_B16_U2_PAIR_JET
    apply_u2_jet_wire_pair<0>(sv, u00[0], u01[0], u10[0], u11[0]);
    apply_u2_jet_wire_pair<1>(sv, u00[1], u01[1], u10[1], u11[1]);
    apply_u2_jet_wire_pair<2>(sv, u00[2], u01[2], u10[2], u11[2]);
    apply_u2_jet_wire_pair<3>(sv, u00[3], u01[3], u10[3], u11[3]);
    apply_u2_jet_wire_pair<4>(sv, u00[4], u01[4], u10[4], u11[4]);
    apply_u2_jet_wire_pair<5>(sv, u00[5], u01[5], u10[5], u11[5]);
    apply_u2_jet_wire_pair<6>(sv, u00[6], u01[6], u10[6], u11[6]);
    apply_u2_jet_wire_pair<7>(sv, u00[7], u01[7], u10[7], u11[7]);
    apply_u2_jet_wire_pair<8>(sv, u00[8], u01[8], u10[8], u11[8]);
    apply_u2_jet_wire_pair<9>(sv, u00[9], u01[9], u10[9], u11[9]);
#elif TN4AD_B15_U2_INPLACE_JET
    apply_u2_jet_wire<0>(sv, u00[0], u01[0], u10[0], u11[0]);
    apply_u2_jet_wire<1>(sv, u00[1], u01[1], u10[1], u11[1]);
    apply_u2_jet_wire<2>(sv, u00[2], u01[2], u10[2], u11[2]);
    apply_u2_jet_wire<3>(sv, u00[3], u01[3], u10[3], u11[3]);
    apply_u2_jet_wire<4>(sv, u00[4], u01[4], u10[4], u11[4]);
    apply_u2_jet_wire<5>(sv, u00[5], u01[5], u10[5], u11[5]);
    apply_u2_jet_wire<6>(sv, u00[6], u01[6], u10[6], u11[6]);
    apply_u2_jet_wire<7>(sv, u00[7], u01[7], u10[7], u11[7]);
    apply_u2_jet_wire<8>(sv, u00[8], u01[8], u10[8], u11[8]);
    apply_u2_jet_wire<9>(sv, u00[9], u01[9], u10[9], u11[9]);
#else
    APPLY_U1_JET: for (int k = 0; k < 10; ++k) {
        apply_u2<10>(sv, k, u00[k], u01[k], u10[k], u11[k]);
    }
#endif
#endif

    // Second entangler.
    entangler_layer<10>(sv, delta);

    // L1: Batch 1 fused 4-trash measurement.
    measure_4trash_fused_jet(sv, out_exc);
}
#endif  // Phase 4: end of run_jet_block (#if 0).

// ========================== Per-wire top-k z-score head ==========================
#if 0  // Phase 4: superseded by run_5q_block_core (templated NQ=5 path).
// ========================== 5-qubit jet sub-block ==========================
// Self-contained 5-qubit block kernel for the jet_split topology. Naive,
// csim-correct implementation that doesn't rely on the NQ=4 / NQ=10 templated
// machinery above. Sized for a 32-amplitude state vector (DIM = 32, HALF = 16).
//
// Per block: encode → repeat DEPTH times { encode again + RX/RZ per wire +
// CRX ring(δ) } → measure ⟨Z⟩ on wires 3 and 4 → exc = (1-⟨Z⟩)/2.
// Same per-block semantics as the SW reference qae_jet_split_inference_ref.cpp.
//
// NOT YET FPGA-tuned: uses pure-register sv[32] and inline gate loops. CSIM
// will pass; synthesis numbers will be far from optimal until follow-up
// passes specialise it the way the 4q/10q paths are.

namespace {

inline void jsp_apply_rx(cx_t sv[32], int wire, qae_t c, qae_t s) {
    const int stride = 1 << wire;
    JSP_RX_OUTER: for (int base = 0; base < 32; base += (stride << 1)) {
        for (int j = 0; j < stride; ++j) {
            #pragma HLS PIPELINE II=1
            int i0 = base + j;
            int i1 = i0 + stride;
            cx_t a = sv[i0];
            cx_t b = sv[i1];
            // [c, -i s; -i s, c] · (a, b)
            sv[i0].re = qae_t(c * a.re + s * b.im);
            sv[i0].im = qae_t(c * a.im - s * b.re);
            sv[i1].re = qae_t(c * b.re + s * a.im);
            sv[i1].im = qae_t(c * b.im - s * a.re);
        }
    }
}

inline void jsp_apply_ry(cx_t sv[32], int wire, qae_t c, qae_t s) {
    const int stride = 1 << wire;
    JSP_RY_OUTER: for (int base = 0; base < 32; base += (stride << 1)) {
        for (int j = 0; j < stride; ++j) {
            #pragma HLS PIPELINE II=1
            int i0 = base + j;
            int i1 = i0 + stride;
            cx_t a = sv[i0];
            cx_t b = sv[i1];
            // [c, -s; s, c] · (a, b)
            sv[i0].re = qae_t(c * a.re - s * b.re);
            sv[i0].im = qae_t(c * a.im - s * b.im);
            sv[i1].re = qae_t(s * a.re + c * b.re);
            sv[i1].im = qae_t(s * a.im + c * b.im);
        }
    }
}

inline void jsp_apply_rz(cx_t sv[32], int wire, qae_t c, qae_t s) {
    const int bit = 1 << wire;
    JSP_RZ: for (int i = 0; i < 32; ++i) {
        #pragma HLS PIPELINE II=1
        cx_t z = sv[i];
        // |0> -> phase exp(-i theta/2), |1> -> phase exp(+i theta/2).
        if ((i & bit) == 0) {
            sv[i].re = qae_t(c * z.re + s * z.im);
            sv[i].im = qae_t(c * z.im - s * z.re);
        } else {
            sv[i].re = qae_t(c * z.re - s * z.im);
            sv[i].im = qae_t(c * z.im + s * z.re);
        }
    }
}

inline void jsp_apply_crx(cx_t sv[32], int control, int target, qae_t c, qae_t s) {
    const int cb = 1 << control;
    const int tb = 1 << target;
    JSP_CRX: for (int i = 0; i < 32; ++i) {
        #pragma HLS PIPELINE II=1
        if ((i & cb) && !(i & tb)) {
            int j = i | tb;
            cx_t a = sv[i];
            cx_t b = sv[j];
            sv[i].re = qae_t(c * a.re + s * b.im);
            sv[i].im = qae_t(c * a.im - s * b.re);
            sv[j].re = qae_t(c * b.re + s * a.im);
            sv[j].im = qae_t(c * b.im - s * a.re);
        }
    }
}

inline qae_t jsp_meas_exc(const cx_t sv[32], int wire) {
    const int bit = 1 << wire;
    mul_t z = mul_t(0);
    JSP_MEAS: for (int i = 0; i < 32; ++i) {
        #pragma HLS PIPELINE II=1
        // <Z>_w = sum_i (|amp|^2) * (-1)^bit; halve via shift to fold into
        // the 0.5 in (1-<Z>)/2 = 0.5 - 0.5*<Z>.
        mul_t p = (sv[i].re * sv[i].re + sv[i].im * sv[i].im) >> 1;
        if (i & bit) z -= p;
        else         z += p;
    }
    return qae_t(0.5) - z;
}

}  // anonymous namespace

// Run a 5-qubit jet sub-block (depth-2, A6 ablation/HWE-style ansatz with
// CRX ring and trainable δ entangler). Reads pt/eta/phi pre-encoded angles
// from the caller (already in qae_t = ap_fixed<W,3>). Writes out_exc[2] for
// the two trash wires (3, 4).
static void run_5q_block(
    const qae_t pt[5], const qae_t eta[5], const qae_t phi[5],
    const qae_t w[20], qae_t delta, qae_t out_exc[2]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=pt  complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    #pragma HLS ARRAY_PARTITION variable=w   complete

    cx_t sv[32];
    #pragma HLS ARRAY_PARTITION variable=sv complete

    INIT_5Q: for (int i = 0; i < 32; ++i) {
        #pragma HLS UNROLL
        sv[i].re = qae_t(0);
        sv[i].im = qae_t(0);
    }
    sv[0].re = qae_t(1);

    qae_t c, s;

    // Initial data upload: RX(eta) RY(pt) RZ(phi) per wire.
    ENC_INIT_5Q: for (int k = 0; k < 5; ++k) {
        get_cs(eta[k], c, s); jsp_apply_rx(sv, k, c, s);
        get_cs(pt[k],  c, s); jsp_apply_ry(sv, k, c, s);
        get_cs(phi[k], c, s); jsp_apply_rz(sv, k, c, s);
    }

    qae_t ent_c, ent_s;
    {
        // CRX angle = π/2 + δ (computed once per call).
        qae_t ent_angle = qae_t(QAE_ENTANGLER_BASE_ANGLE) + delta;
        get_cs(ent_angle, ent_c, ent_s);
    }

    DEPTH_5Q: for (int d = 0; d < QAE_DEPTH; ++d) {
        // Data re-upload.
        ENC_RE_5Q: for (int k = 0; k < 5; ++k) {
            get_cs(eta[k], c, s); jsp_apply_rx(sv, k, c, s);
            get_cs(pt[k],  c, s); jsp_apply_ry(sv, k, c, s);
            get_cs(phi[k], c, s); jsp_apply_rz(sv, k, c, s);
        }
        // Trainable RX, RZ per wire.
        TRAIN_5Q: for (int k = 0; k < 5; ++k) {
            qae_t rx_ang = w[(d * 5 + k) * QAE_NROT + 0];
            qae_t rz_ang = w[(d * 5 + k) * QAE_NROT + 1];
            get_cs(rx_ang, c, s); jsp_apply_rx(sv, k, c, s);
            get_cs(rz_ang, c, s); jsp_apply_rz(sv, k, c, s);
        }
        // CRX ring entangler (5 edges, control = k, target = (k+1) % 5).
        CRX_RING_5Q: for (int k = 0; k < 5; ++k) {
            int t = (k == 4) ? 0 : (k + 1);
            jsp_apply_crx(sv, k, t, ent_c, ent_s);
        }
    }

    // Measure trash wires {3, 4}.
    out_exc[0] = jsp_meas_exc(sv, 3);
    out_exc[1] = jsp_meas_exc(sv, 4);
}
#endif  // Phase 4: end of naive 5q sub-block (#if 0).

// 9 trash excitations in jet_split order
// [met, ele0, ele1, mu0, mu1, jet0_0, jet0_1, jet1_0, jet1_1].
// z = (p - mu) * inv_sigma; clamp to positive; sum the top-QAE_TOPK (=2).
static score_t topk_z_score(
    const qae_t met_exc[1], const qae_t ele_exc[2],
    const qae_t mu_exc[2],  const qae_t jet0_exc[2], const qae_t jet1_exc[2],
    const score_t wire_mu[QAE_NUM_TRASH],
    const score_t wire_inv_sigma[QAE_NUM_TRASH]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=wire_mu complete
    #pragma HLS ARRAY_PARTITION variable=wire_inv_sigma complete

    score_t exc[QAE_NUM_TRASH];
    #pragma HLS ARRAY_PARTITION variable=exc complete
    exc[0] = score_t(met_exc[0]);
    exc[1] = score_t(ele_exc[0]);  exc[2] = score_t(ele_exc[1]);
    exc[3] = score_t(mu_exc[0]);   exc[4] = score_t(mu_exc[1]);
    exc[5] = score_t(jet0_exc[0]); exc[6] = score_t(jet0_exc[1]);
    exc[7] = score_t(jet1_exc[0]); exc[8] = score_t(jet1_exc[1]);

#if TN4AD_B28_UNROLL_TOPK
    // Step 2 (B28): all 9 z-scores in parallel, then comparator tree fully
    // unrolled. Same bit-exact top-2 sum but no sequential RAW dep.
    score_t zp_arr[QAE_NUM_TRASH];
    #pragma HLS ARRAY_PARTITION variable=zp_arr complete
    TOPK_PARALLEL: for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        #pragma HLS UNROLL
        score_t z = (exc[i] - wire_mu[i]) * wire_inv_sigma[i];
        zp_arr[i] = (z > score_t(0)) ? z : score_t(0);
    }
    score_t top1 = 0, top2 = 0;
    TOPK_COMPARE: for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        #pragma HLS UNROLL
        if (zp_arr[i] > top1)      { top2 = top1; top1 = zp_arr[i]; }
        else if (zp_arr[i] > top2) { top2 = zp_arr[i]; }
    }
#else
    // Track the top-2 positive z-scores (QAE_TOPK == 2).
    score_t top1 = 0;
    score_t top2 = 0;
    for (int i = 0; i < QAE_NUM_TRASH; ++i) {
        #pragma HLS PIPELINE II=1
        score_t z = (exc[i] - wire_mu[i]) * wire_inv_sigma[i];
        score_t zp = (z > score_t(0)) ? z : score_t(0);
        if (zp > top1) {
            top2 = top1;
            top1 = zp;
        } else if (zp > top2) {
            top2 = zp;
        }
    }
#endif
    return top1 + top2;
}

// ========================== Block dataflow wrappers ==========================
// Each wrapper unpacks its slice of encoded_input into local arrays and runs
// the corresponding block, writing its trash excitations into a dedicated
// output buffer (single-producer / single-consumer -> clean DATAFLOW channel).
//
// encoded_input[19][3] layout: [0]=MET, [1..4]=electrons, [5..8]=muons,
// [9..18]=jets, each (pt, eta, phi); MET eta slot ([0][1]) unused.

static void run_met_block_from_encoded(
    const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const qae_t met_w[QAE_MET_W_LEN], qae_t out_exc[1]
) {
    #pragma HLS INLINE off
    run_met_block(encoded_input[0][0], encoded_input[0][2], met_w, out_exc);
}

#if !TN4AD_B4_1
// Only compiled in the un-shared ele/mu dispatch path (B4_1=0). With B4_1=1,
// tn4ad routes through run_ele_mu_blocks_shared directly and these thunks
// are dead — gating them so HLS doesn't generate hardware for them.
static void run_ele_block_from_encoded(
    const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const qae_t ele_w[QAE_ELE_W_LEN], const qae_t delta_ele[1], qae_t out_exc[2]
) {
    #pragma HLS INLINE off
    qae_t pt[4], eta[4], phi[4];
    #pragma HLS ARRAY_PARTITION variable=pt  complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    UNPACK_ELE: for (int i = 0; i < 4; ++i) {
        #pragma HLS UNROLL
        pt[i]  = encoded_input[1 + i][0];
        eta[i] = encoded_input[1 + i][1];
        phi[i] = encoded_input[1 + i][2];
    }
    (void)delta_ele;
    run_ele_block(pt, eta, phi, ele_w,
                  QAE_ELE_W_C, QAE_ELE_W_S,
                  qae_t(QAE_DELTA_ELE_C), qae_t(QAE_DELTA_ELE_S), out_exc);
}

static void run_mu_block_from_encoded(
    const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const qae_t mu_w[QAE_MU_W_LEN], const qae_t delta_mu[1], qae_t out_exc[2]
) {
    #pragma HLS INLINE off
    qae_t pt[4], eta[4], phi[4];
    #pragma HLS ARRAY_PARTITION variable=pt  complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    UNPACK_MU: for (int i = 0; i < 4; ++i) {
        #pragma HLS UNROLL
        pt[i]  = encoded_input[5 + i][0];
        eta[i] = encoded_input[5 + i][1];
        phi[i] = encoded_input[5 + i][2];
    }
    (void)delta_mu;
    run_mu_block(pt, eta, phi, mu_w,
                 QAE_MU_W_C, QAE_MU_W_S,
                 qae_t(QAE_DELTA_MU_C), qae_t(QAE_DELTA_MU_S), out_exc);
}
#endif // !TN4AD_B4_1 (run_ele/mu_block_from_encoded thunks)

#if !TN4AD_B4_1_JET
// jet0 sub-block — jets 0..4 occupy encoded_input sites 9..13.
// Compiled when B4_1_JET=0 (parallel-jets mode). The DATAFLOW wrapper
// run_jets_parallel_unshared below calls both thunks side-by-side so HLS
// instantiates two physical run_5q_block_core engines running concurrently.
static void run_jet0_block_from_encoded(
    const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const qae_t jet0_w[QAE_JET0_W_LEN], const qae_t delta_jet0[1],
    qae_t out_exc[2]
) {
    #pragma HLS INLINE off
    qae_t pt[5], eta[5], phi[5];
    #pragma HLS ARRAY_PARTITION variable=pt  complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    UNPACK_JET0: for (int i = 0; i < 5; ++i) {
        #pragma HLS UNROLL
        pt[i]  = encoded_input[9 + i][0];
        eta[i] = encoded_input[9 + i][1];
        phi[i] = encoded_input[9 + i][2];
    }
    (void)delta_jet0;
    run_5q_block_core(pt, eta, phi, jet0_w,
                      QAE_JET0_W_C, QAE_JET0_W_S,
                      qae_t(QAE_DELTA_JET0_C), qae_t(QAE_DELTA_JET0_S),
                      out_exc);
}

// jet1 sub-block — jets 5..9 occupy encoded_input sites 14..18.
static void run_jet1_block_from_encoded(
    const qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const qae_t jet1_w[QAE_JET1_W_LEN], const qae_t delta_jet1[1],
    qae_t out_exc[2]
) {
    #pragma HLS INLINE off
    qae_t pt[5], eta[5], phi[5];
    #pragma HLS ARRAY_PARTITION variable=pt  complete
    #pragma HLS ARRAY_PARTITION variable=eta complete
    #pragma HLS ARRAY_PARTITION variable=phi complete
    UNPACK_JET1: for (int i = 0; i < 5; ++i) {
        #pragma HLS UNROLL
        pt[i]  = encoded_input[14 + i][0];
        eta[i] = encoded_input[14 + i][1];
        phi[i] = encoded_input[14 + i][2];
    }
    (void)delta_jet1;
    run_5q_block_core(pt, eta, phi, jet1_w,
                      QAE_JET1_W_C, QAE_JET1_W_S,
                      qae_t(QAE_DELTA_JET1_C), qae_t(QAE_DELTA_JET1_S),
                      out_exc);
}

// Parallel-jets dispatch is now inlined at the tn4ad call site (see below)
// so the top-level DATAFLOW region directly schedules jet0 and jet1 as
// concurrent processes — nesting a second DATAFLOW inside a wrapper would
// fail HLS canonicalization.
#endif // !TN4AD_B4_1_JET

// ========================== Top-level HLS entry ==========================
//
// Signature unchanged from the original scaffold so the Vitis flow
// (sources.tcl, set_top tn4ad) keeps working.

void tn4ad(
    const data_t encoded_input_axi[SMPO_INPUT_SITES][SMPO_PHYS_IN],
    const data_t weights_axi[QAE_WEIGHTS_TOTAL],
    data_t* norm_score,
    bool* trigger_decision
) {
    // don't change this
    #pragma HLS INTERFACE s_axilite port=return
    #pragma HLS INTERFACE m_axi port=encoded_input_axi offset=slave bundle=gmem0
    #pragma HLS INTERFACE m_axi port=weights_axi offset=slave bundle=gmem1
    #pragma HLS INTERFACE m_axi port=trigger_decision offset=slave bundle=gmem2
    #pragma HLS INTERFACE s_axilite port=norm_score

#if !TN4AD_T3
    // T3 default = 1 → DATAFLOW disabled. Jet dominates latency (~50k cycles
    // vs ~620 for ele/mu and ~44 for MET), so running them in parallel saves
    // only ~1-2k cycles while forcing HLS to replicate hardware and route
    // FIFOs between processes. Sequencing them shrinks LUT pressure
    // dramatically with negligible latency cost.
    #pragma HLS DATAFLOW
#endif

#if TN4AD_B4_2
    // B4.2: ONE shared trig pipeline across the entire tn4ad call tree.
    // Without this cap, get_cs (hls::cosf + hls::sinf) was instantiated at
    // every call site (30+ per event), accounting for most of MET's 44k LUT
    // and a large chunk of ele/mu/jet LUTs.
    #pragma HLS ALLOCATION function instances=get_cs limit=TN4AD_GET_CS_LIMIT
#endif

    // Local pre-normalized input buffer (random access, ping-pong RAM).
    qae_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN];
    #pragma HLS ARRAY_PARTITION variable=encoded_input complete dim=1
    #pragma HLS ARRAY_PARTITION variable=encoded_input complete dim=2

    // Per-block RAW trainable-angle buffers + per-wire scoring stats +
    // 4 trainable entangler δ scalars (jet_split: ele, mu, jet0, jet1).
    qae_t met_w_buf[QAE_MET_W_LEN];
    qae_t ele_w_buf[QAE_ELE_W_LEN];
    qae_t mu_w_buf[QAE_MU_W_LEN];
    qae_t jet0_w_buf[QAE_JET0_W_LEN];
    qae_t jet1_w_buf[QAE_JET1_W_LEN];
    score_t wire_mu_buf[QAE_NUM_TRASH];
    score_t wire_inv_sigma_buf[QAE_NUM_TRASH];
    qae_t delta_ele_buf[1];
    qae_t delta_mu_buf[1];
    qae_t delta_jet0_buf[1];
    qae_t delta_jet1_buf[1];
    #pragma HLS ARRAY_PARTITION variable=met_w_buf complete
    #pragma HLS ARRAY_PARTITION variable=ele_w_buf complete
    #pragma HLS ARRAY_PARTITION variable=mu_w_buf  complete
    #pragma HLS ARRAY_PARTITION variable=jet0_w_buf complete
    #pragma HLS ARRAY_PARTITION variable=jet1_w_buf complete
    #pragma HLS ARRAY_PARTITION variable=wire_mu_buf complete
    #pragma HLS ARRAY_PARTITION variable=wire_inv_sigma_buf complete
    #pragma HLS ARRAY_PARTITION variable=delta_ele_buf complete
    #pragma HLS ARRAY_PARTITION variable=delta_mu_buf  complete
    #pragma HLS ARRAY_PARTITION variable=delta_jet0_buf complete
    #pragma HLS ARRAY_PARTITION variable=delta_jet1_buf complete

    // Per-block trash excitations (single-producer per block).
    qae_t met_exc[1];
    qae_t ele_exc[2];
    qae_t mu_exc[2];
    qae_t jet0_exc[2];
    qae_t jet1_exc[2];
    #pragma HLS ARRAY_PARTITION variable=met_exc  complete
    #pragma HLS ARRAY_PARTITION variable=ele_exc  complete
    #pragma HLS ARRAY_PARTITION variable=mu_exc   complete
    #pragma HLS ARRAY_PARTITION variable=jet0_exc complete
    #pragma HLS ARRAY_PARTITION variable=jet1_exc complete

    // Stage 1: load input from m_axi into local buffer (own dataflow process).
    load_input(encoded_input_axi, encoded_input);

    // Stage 2: load weights from m_axi into per-block buffers + deltas.
    load_weights(weights_axi, met_w_buf, ele_w_buf, mu_w_buf,
                 jet0_w_buf, jet1_w_buf,
                 wire_mu_buf, wire_inv_sigma_buf,
                 delta_ele_buf, delta_mu_buf,
                 delta_jet0_buf, delta_jet1_buf);

    // Stages 3-7: the five particle blocks run concurrently as DATAFLOW
    // processes, each consuming its own slice of encoded_input + its weights
    // (and, for ele/mu/jet0/jet1, its trainable entangler δ scalar).
    run_met_block_from_encoded(encoded_input, met_w_buf, met_exc);
#if TN4AD_B4_1
    // B4.1: real shared 4q engine. ONE call site, time-multiplexed across
    // ele/mu inside the dispatcher (which holds the ALLOCATION pragma).
    run_ele_mu_blocks_shared(encoded_input,
                             ele_w_buf, mu_w_buf,
                             delta_ele_buf, delta_mu_buf,
                             ele_exc, mu_exc);
#else
    run_ele_block_from_encoded(encoded_input, ele_w_buf, delta_ele_buf, ele_exc);
    run_mu_block_from_encoded(encoded_input, mu_w_buf, delta_mu_buf, mu_exc);
#endif
#if TN4AD_B4_1_JET
    // Shared 5q engine, mirror of run_ele_mu_blocks_shared. Sequential jets.
    run_jet0_jet1_blocks_shared(encoded_input,
                                jet0_w_buf, jet1_w_buf,
                                delta_jet0_buf, delta_jet1_buf,
                                jet0_exc, jet1_exc);
#else
    // Parallel jets: dispatch directly from tn4ad so the top-level DATAFLOW
    // (above, gated by TN4AD_T3) sees two separate processes and instantiates
    // two physical run_5q_block_core engines running concurrently. Going
    // through a wrapper with its own #pragma HLS DATAFLOW would nest dataflow
    // regions, which Vitis HLS rejects.
    run_jet0_block_from_encoded(encoded_input, jet0_w_buf, delta_jet0_buf, jet0_exc);
    run_jet1_block_from_encoded(encoded_input, jet1_w_buf, delta_jet1_buf, jet1_exc);
#endif

    // Stage 8: per-wire top-2 z-score anomaly score + threshold trigger.
    score_t score = topk_z_score(met_exc, ele_exc, mu_exc, jet0_exc, jet1_exc,
                                 wire_mu_buf, wire_inv_sigma_buf);

    *norm_score = data_t(score);
    *trigger_decision = (score > QAE_TRIGGER_THRESHOLD);
}
