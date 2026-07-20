// src/Test.cc
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <map>

#include "weights.h"
#include "QML_QAE.h"
#include "QAE_Inference.h"   // double-precision software reference (testbench-only)
#include <hls_math.h>

// Warn when |hw_score - sw_score| exceeds this. v6 amplifies excitation
// quantization by up to ~4.3e3 (inv_sigma_max), so the regression bound is
// looser than v4's; tighten once you have a calibrated trigger threshold.
#define QAE_REF_TOL 0.05

// Site ordering (identity here; spectral reordering can be re-enabled by
// changing the values below). 0=MET, 1-4=electrons, 5-8=muons, 9-18=jets.
std::map<int, int> particle_map = {
    {0, 0},    // MET
    {1, 1},    // Electron 0
    {2, 2},    // Electron 1
    {3, 3},    // Electron 2
    {4, 4},    // Electron 3
    {5, 5},    // Muon 0
    {6, 6},    // Muon 1
    {7, 7},    // Muon 2
    {8, 8},    // Muon 3
    {9, 9},    // Jet 0
    {10, 10},  // Jet 1
    {11, 11},  // Jet 2
    {12, 12},  // Jet 3
    {13, 13},  // Jet 4
    {14, 14},  // Jet 5
    {15, 15},  // Jet 6
    {16, 16},  // Jet 7
    {17, 17},  // Jet 8
    {18, 18},  // Jet 9
};

// ===== Physics normalization (raw physics value -> gate angle) =====
// Matches quantum_encoding.py norm_scheme="physics" and paper-model SW ref defines.h:
//   pt:  clip( log(max(pt,1e-6)+1) / PT_LOG_MAX, 0, 1 ) * pi   -> [0, pi]
//   eta: clip( eta / ETA_MAX, -1, 1 ) * pi                     -> [-pi, pi]
//   phi: clip( phi, -pi, pi )
static inline data_t norm_pt(data_t pt) {
    data_t base = (pt > data_t(1e-6)) ? pt : data_t(1e-6);
    data_t lg = std::log(base + data_t(1.0)) / QAE_PT_LOG_MAX;
    if (lg < data_t(0.0)) lg = data_t(0.0);
    if (lg > data_t(1.0)) lg = data_t(1.0);
    return lg * data_t(M_PI);
}
static inline data_t norm_eta(data_t eta) {
    data_t v = eta / QAE_ETA_MAX;
    if (v < data_t(-1.0)) v = data_t(-1.0);
    if (v > data_t(1.0)) v = data_t(1.0);
    return v * data_t(M_PI);
}
static inline data_t norm_phi(data_t phi) {
    if (phi < data_t(-M_PI)) phi = data_t(-M_PI);
    if (phi > data_t(M_PI)) phi = data_t(M_PI);
    return phi;
}

/// Load and embed inputs (apply physics normalization while packing the
/// 57 raw features into the 19-site (pt, eta, phi) AXI layout).
void load_input(
    const data_t input[INPUT_FEATURES],
    data_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN]
) {
    int feature_idx = 0;

    // Particle 0: MET (eta field consumed but unused by the MET circuit)
    encoded_input[particle_map[0]][0] = norm_pt(input[feature_idx++]);   // pt
    feature_idx++;                                                       // MET eta (unused)
    encoded_input[particle_map[0]][1] = data_t(0.0);
    encoded_input[particle_map[0]][2] = norm_phi(input[feature_idx++]);  // phi
    // Particles 1-4: Electrons
    for (int i = 0; i < 4; i++) {
        encoded_input[particle_map[1+i]][0] = norm_pt(input[feature_idx++]);   // pt
        encoded_input[particle_map[1+i]][1] = norm_eta(input[feature_idx++]);  // eta
        encoded_input[particle_map[1+i]][2] = norm_phi(input[feature_idx++]);  // phi
    }
    // Particles 5-8: Muons
    for (int i = 0; i < 4; i++) {
        encoded_input[particle_map[5+i]][0] = norm_pt(input[feature_idx++]);   // pt
        encoded_input[particle_map[5+i]][1] = norm_eta(input[feature_idx++]);  // eta
        encoded_input[particle_map[5+i]][2] = norm_phi(input[feature_idx++]);  // phi
    }
    // Particles 9-18: Jets
    for (int i = 0; i < 10; i++) {
        encoded_input[particle_map[9+i]][0] = norm_pt(input[feature_idx++]);   // pt
        encoded_input[particle_map[9+i]][1] = norm_eta(input[feature_idx++]);  // eta
        encoded_input[particle_map[9+i]][2] = norm_phi(input[feature_idx++]);  // phi
    }
}

// Map the 57-feature tn4ad input layout (interleaved pt/eta/phi per particle,
// with a placeholder MET-eta slot at index 1) into the 56-feature grouped
// layout that paper-model SW ref's reference expects (PARTICLE_INDICES in
// paper-model SW ref_inference_ref.cpp: MET pt/phi, then ele pt[4]/eta[4]/phi[4], etc. —
// same layout as qae_v4 since the input feature schema didn't change).
static void map_to_qae_raw(const data_t input[INPUT_FEATURES], double x[56]) {
    x[0] = input[0];                // MET pt
    x[1] = input[2];                // MET phi  (input[1] = unused MET-eta slot)
    for (int i = 0; i < 4; i++) {   // electrons
        x[2  + i] = input[3  + 3 * i];  // pt
        x[6  + i] = input[4  + 3 * i];  // eta
        x[10 + i] = input[5  + 3 * i];  // phi
    }
    for (int i = 0; i < 4; i++) {   // muons
        x[14 + i] = input[15 + 3 * i];
        x[18 + i] = input[16 + 3 * i];
        x[22 + i] = input[17 + 3 * i];
    }
    for (int i = 0; i < 10; i++) {  // jets
        x[26 + i] = input[27 + 3 * i];
        x[36 + i] = input[28 + 3 * i];
        x[46 + i] = input[29 + 3 * i];
    }
}

int main(int argc, char **argv) {

   // Verify weights loaded (spot-check a few slots of the packed paper-model SW ref weights)
   std::cout << "=== WEIGHT VERIFICATION ===" << std::endl;
   std::cout << "  MET_W[0]            = weights1_data[" << QAE_MET_W_OFFSET << "]   = "
             << weights1_data[QAE_MET_W_OFFSET] << std::endl;
   std::cout << "  JET_W[0]            = weights1_data[" << QAE_JET_W_OFFSET << "]  = "
             << weights1_data[QAE_JET_W_OFFSET] << std::endl;
   std::cout << "  WIRE_MU[0]          = weights1_data[" << QAE_WIRE_MU_OFFSET << "]  = "
             << weights1_data[QAE_WIRE_MU_OFFSET] << std::endl;
   std::cout << "  WIRE_INV_SIGMA[8]   = weights1_data[" << (QAE_WIRE_INV_SIGMA_OFFSET + 8) << "] = "
             << weights1_data[QAE_WIRE_INV_SIGMA_OFFSET + 8] << std::endl;
   std::cout << "  DELTA_ELE           = weights1_data[" << QAE_DELTA_ELE_OFFSET << "] = "
             << weights1_data[QAE_DELTA_ELE_OFFSET] << std::endl;
   std::cout << "  DELTA_JET           = weights1_data[" << QAE_DELTA_JET_OFFSET << "] = "
             << weights1_data[QAE_DELTA_JET_OFFSET] << std::endl;
   std::cout << "============================" << std::endl;

   std::string inDir = "/sdf/home/i/ivange/qvae_synthesis/firmware/shared/tn4ad/";
   std::vector<std::string> samples = {"background"};
   std::string quantization = "_float32";

   for (const auto& sample : samples) {
      std::cout << "=== Processing sample: " << sample << " ===" << std::endl;
      std::ifstream fin(inDir+"data/inputs/"+sample+".dat");
      std::ifstream fref(inDir+"data/references/19_1/"+sample+".dat");
#ifdef RTL_SIM
      std::string RESULTS_LOG = inDir+"data/results_rtlsim/"+sample+".log";
#else
      std::string RESULTS_LOG = inDir+"data/results_csim/19_1/"+sample+quantization+".log";
#endif
      std::ofstream fout(RESULTS_LOG);

      std::string iline;
      std::string rline;
      int event_count = 0;
      bool has_reference = fref.is_open();

      // ---- Running HW (fixed-point kernel) vs SW (paper-model SW ref double reference) stats ----
      double ref_max_abs = 0.0;
      double ref_sum_abs = 0.0;
      double ref_max_rel = 0.0;            // only counted when |ref_score| > 1e-3
      int ref_nonzero_ev = 0;              // events with meaningful (> 1e-3) reference score
      int ref_warn_ev = 0;                 // events that tripped the QAE_REF_TOL warning
      int ref_trigger_disagree = 0;        // events where HW and SW disagree about firing the trigger
      int worst_ev = -1;
      double worst_hw = 0.0, worst_sw = 0.0;

      if (!has_reference) {
         std::cout << "WARNING: Reference file not found, will skip comparison" << std::endl;
      }

      if (fin.is_open()) {
         std::cout << "INFO: Reading input data..." << std::endl;

         while (std::getline(fin, iline)) {
            if (event_count % CHECKPOINT_INTERVAL == 0) {
               std::cout << "Processing event " << event_count << std::endl;
            }

            // Parse input line (57 raw features)
            char* cstr = const_cast<char*>(iline.c_str());
            char* token;
            std::vector<float> input_vec;
            token = strtok(cstr, " ");
            while (token != NULL) {
               input_vec.push_back(atof(token));
               token = strtok(NULL, " ");
            }

            // Prepare inputs
            data_t input[INPUT_FEATURES];
            for (int i = 0; i < INPUT_FEATURES; i++) {
               input[i] = (i < input_vec.size()) ? input_vec[i] : 0.0;
            }
            // Load and normalize input (physics norm happens here)
            data_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN];
            load_input(input, encoded_input);

            // Run inference (HW: fixed-point HLS kernel)
            data_t norm_score;
            bool trigger_decision;
            tn4ad(encoded_input, weights1_data, &norm_score, &trigger_decision);

            // SW reference: paper-model SW ref double-precision kernel on the same raw event
            double x_ref[56];
            map_to_qae_raw(input, x_ref);
            double ref_score = qae_anomaly_score_ref(x_ref);
            bool ref_trigger = (score_t(ref_score) > QAE_TRIGGER_THRESHOLD);

            // Per-event diff + running stats
            double diff_abs = std::abs((double)norm_score - ref_score);
            double diff_rel = (std::abs(ref_score) > 1e-3) ? diff_abs / std::abs(ref_score) : 0.0;
            ref_sum_abs += diff_abs;
            if (diff_abs > ref_max_abs) {
               ref_max_abs = diff_abs;
               worst_ev = event_count;
               worst_hw = (double)norm_score;
               worst_sw = ref_score;
            }
            if (std::abs(ref_score) > 1e-3) {
               ref_nonzero_ev++;
               if (diff_rel > ref_max_rel) ref_max_rel = diff_rel;
            }
            if (trigger_decision != ref_trigger) ref_trigger_disagree++;

            // Warn on any event that drifts beyond the regression tolerance.
            if (diff_abs > QAE_REF_TOL) {
               ref_warn_ev++;
               if (ref_warn_ev <= 10) {
                  std::cout << "  WARN ev " << event_count
                            << ": HW=" << (double)norm_score
                            << "  SW=" << ref_score
                            << "  |d|=" << diff_abs << std::endl;
               }
            }

            // Write outputs: HW score | trigger | SW reference score (so offline
            // diffs of the log file can spot drift without re-running the SW ref).
            fout << norm_score << " " << trigger_decision << " " << ref_score << std::endl;

            // Checkpoint comparison (if reference available)
            if (has_reference && std::getline(fref, rline)) {
               if (event_count % CHECKPOINT_INTERVAL == 0) {
                  cstr = const_cast<char*>(rline.c_str());
                  std::vector<float> ref_vec;
                  token = strtok(cstr, " ");
                  while (token != NULL) {
                     ref_vec.push_back(atof(token));
                     token = strtok(NULL, " ");
                  }

                  std::cout << "  Reference: norm=" << ref_vec[0] << std::endl;
                  std::cout << "  Computed:  norm=" << float(norm_score) << std::endl;
                  std::cout << "  Percent difference: " << 100.0 * std::abs(float(norm_score) - ref_vec[0]) / (std::abs(ref_vec[0]) + 1e-6) << "%" << std::endl;
               }
            }

            event_count++;
            if(MAX_EVENTS > 0 && event_count >= MAX_EVENTS) {
               break;
            }
         }

         fin.close();
         if (has_reference) fref.close();
         std::cout << "INFO: Processed " << event_count << " events" << std::endl;

         // ---- HW-vs-SW comparison summary for this sample ----
         double mean_abs = (event_count > 0) ? ref_sum_abs / event_count : 0.0;
         std::cout << "=== HW (HLS kernel) vs SW (paper-model SW ref double ref) ===" << std::endl;
         std::cout << "  events processed       : " << event_count << std::endl;
         std::cout << "  events with SW>1e-3    : " << ref_nonzero_ev << std::endl;
         std::cout << "  max |HW-SW|            : " << ref_max_abs << std::endl;
         std::cout << "  mean |HW-SW|           : " << mean_abs << std::endl;
         std::cout << "  max rel (SW>1e-3)      : " << ref_max_rel << std::endl;
         std::cout << "  trigger disagreements  : " << ref_trigger_disagree << std::endl;
         std::cout << "  events exceeding tol   : " << ref_warn_ev
                   << "   (tolerance = " << QAE_REF_TOL << ")" << std::endl;
         if (worst_ev >= 0) {
            std::cout << "  worst event #" << worst_ev
                      << ": HW=" << worst_hw << "  SW=" << worst_sw << std::endl;
         }
         std::cout << "=================================================" << std::endl;

      } else {
         std::cout << "INFO: Unable to open input file, using default zero input." << std::endl;

         // Default zero input test
         data_t input[INPUT_FEATURES] = {0};
         data_t encoded_input[SMPO_INPUT_SITES][SMPO_PHYS_IN];
         load_input(input, encoded_input);
         data_t norm_score;
         bool trigger_decision;

         tn4ad(encoded_input, weights1_data, &norm_score, &trigger_decision);

         // Cross-check against the software reference for consistency.
         double x_ref[56];
         map_to_qae_raw(input, x_ref);
         double ref_score = qae_anomaly_score_ref(x_ref);

         std::cout << "Default test - HW norm_score: " << norm_score
               << ", trigger: " << trigger_decision
               << ", SW ref: " << ref_score
               << ", |d|: " << std::abs((double)norm_score - ref_score) << std::endl;
         fout << norm_score << " " << trigger_decision << " " << ref_score << std::endl;
      }

      fout.close();
      std::cout << "INFO: Saved results to " << RESULTS_LOG << std::endl;
      std::cout << "=== Finishing running on sample: " << sample << " ===" << std::endl;
   }
   return 0;
}
