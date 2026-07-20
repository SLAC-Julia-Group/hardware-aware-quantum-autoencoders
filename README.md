# Hardware-Aware Quantum Autoencoders

Companion code for the paper *Hardware-Aware Quantum Autoencoders for Real-Time
Anomaly Detection at the LHC*.

Two hybrid quantum–classical anomaly-detection models targeting the CERN LHC
L1/HLT trigger environment:

- **`hybrid_vae`** — quantum encoder (56 → 32 qubit-embedded features) fused
  with a small classical MLP decoder + latent scorer. Multi-basis Pauli
  measurements (⟨Z⟩, ⟨X⟩, ⟨Y⟩, ⟨ZZ⟩, ⟨XX⟩) with a 32→16→3 dense head.
  ~6.1 µs end-to-end on an Alveo U200 SLR.
- **`qae`** — shallow trash-qubit quantum autoencoder (1-4-4-5-5 particle
  partition, depth 1, RX-only, no data re-upload). ~0.47 µs steady-state
  latency per event on an Alveo U200 SLR.

Both models are trained on the 4-lepton anomaly detection dataset, evaluated
against the *A → 4ℓ* signal, and hand-ported to synthesizable C++ for Vitis
HLS 2023.1 targeting the Xilinx Alveo U200 at a 5.5 ns target clock.

## Repository layout

```
├── Training/                       # PyTorch training + evaluation
│   ├── models/
│   │   ├── hybrid_quantum_vae.py       # HybridQuantumVAE
│   │   ├── qae.py                      # ParticleQAEAnomalyModel
│   │   └── quantum_encoding.py         # shared H5 loader + physics normalizer
│   ├── training.py                     # train {hybrid_vae, qae}
│   ├── eval.py                         # ROC / TPR@FPR / anomaly-score plots
│   ├── environment.yml                 # conda env
│   └── requirements.txt                # pip alternative
└── HLS/
    ├── hybrid_vae/                     # HLS kernel — hybrid VAE
    │   ├── include/                        # HYBRID_VAE_Inference.h, weights, defines, …
    │   └── src/                            # QML_QAE.cc top, Test.cc, SW reference
    └── qae/                            # HLS kernel — QAE
        ├── include/
        └── src/
```

## Install

**Python** (training + evaluation) — Python 3.10+. Pick conda or pip:

```bash
cd Training/
conda env create -f environment.yml && conda activate qml
# or
pip install -r requirements.txt
```

**Vitis HLS** (FPGA synthesis) — only needed to synthesize the `HLS/*/`
kernels:

- **Vitis HLS 2023.1** (tested version).
- Target device: **Xilinx Alveo U200** (`xcu200-fsgd2104-2-e`), 5.5 ns clock.
- `source /opt/Xilinx/Vitis_HLS/2023.1/settings64.sh` (adjust to your install).

## Training

```bash
cd Training/

# Hybrid VAE (quantum encoder + classical decoder)
python training.py --model-type hybrid_vae --epochs 100 --batch-size 1024

# QAE (quantum autoencoder, trash-qubit reconstruction score)
python training.py --model-type qae         --epochs 100 --batch-size 1024
```

Evaluation (ROC curves, TPR at FPR = 10⁻⁵, anomaly-score histograms):

```bash
python eval.py --model-type hybrid_vae
python eval.py --model-type qae
```

Checkpoints, plots, and metrics land in `Training/outputs/`.

## HLS kernels

Each model ships as a pair of `include/` + `src/` folders — plain C++
targeting Vitis HLS 2023.1. Drop them into your own HLS project (any
`tn4ad`-style scaffold works); the top-level function is `tn4ad` in
`src/QML_QAE.cc`, and `src/Test.cc` is a CSV-writing testbench that diffs the
HLS output against the CPU reference (`src/*_inference_ref.cpp`) for
bit-exact regression.

The reference kernels also build standalone as plain C++:

```bash
g++ -O3 -std=c++17 \
    -I HLS/qae/include \
    HLS/qae/src/qae_inference_ref.cpp \
    <your_driver>.cpp -o qae_sw
```

The reference takes a length-56 double-precision physics feature vector and
returns a scalar anomaly score.

## Data

Training uses the ATLAS-style 4-lepton HL-LHC anomaly detection release
(56 features per event: MET + up to 4 electrons + 4 muons + 10 jets). The
default path in `Training/training.py` points to a NERSC CFS location; set
`--data /path/to/background_for_training.h5` to override.

## Results snapshot

Ato4l signal, 2 M background events, embedded thresholds (FPR = 10⁻⁵ on the
background test set):

| Model         | AUC   | TPR @ FPR=1e-5 | HLS latency (Alveo U200 @ 5.5 ns)     |
|---------------|-------|----------------|---------------------------------------|
| `hybrid_vae`  | 0.88  | ~5%            | ~6.09 µs / event (T3=1, no DATAFLOW)  |
| `qae`         | 0.87  | ~5%            | ~0.47 µs / event (DATAFLOW II=85)     |

Both fit inside a single SLR of the U200 with WNS ≥ 0 at the 5.5 ns target
clock.

## Citation

If you use this code or the trained models, please cite the paper (bibtex to
appear on publication).

## License

See `LICENSE`.
