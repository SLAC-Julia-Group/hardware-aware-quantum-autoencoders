# Hardware-Aware Quantum Autoencoders

Companion code for the paper *Hardware-Aware Quantum Autoencoders for Real-Time
Anomaly Detection at the LHC*.

This repository contains two hybrid quantum–classical anomaly-detection models
targeting the CERN LHC L1/HLT trigger environment:

- **`hybrid_vae`** — a quantum encoder (56 → 32 qubit-embedded features) fused
  with a small classical MLP decoder + latent scorer. Multi-basis Pauli
  measurements (⟨Z⟩, ⟨X⟩, ⟨Y⟩, ⟨ZZ⟩, ⟨XX⟩) with a 32→16→3 dense head.
  ~6.1 µs end-to-end on an Alveo U200 SLR.
- **`qae`** — a shallow trash-qubit quantum autoencoder (1-4-4-5-5 particle
  partition, depth 1, RX-only, no data re-upload). ~0.47 µs steady-state
  latency per event on an Alveo U200 SLR.

Both models are trained on the 4-lepton anomaly detection dataset, evaluated
against the *A → 4ℓ* signal, and hand-ported to synthesizable C++ for Vitis HLS
2023.1 targeting the Xilinx Alveo U200 at a 5.5 ns target clock.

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
├── HLS/
│   ├── hybrid_vae/                     # Vitis HLS firmware tree — hybrid VAE
│   │   ├── firmware/shared/tn4ad/          # HLS kernel (src/include/tcl/Makefile)
│   │   ├── OPTIMIZATIONS.md                # per-step latency/area log
│   │   ├── LATENCY_IMPROVEMENT_{PLAN,RESULTS}.md
│   │   ├── plots/                          # csynth resource + latency figures
│   │   └── setup.sh                        # environment shim
│   └── qae/                            # Vitis HLS firmware tree — QAE
│       ├── firmware/shared/tn4ad/
│       ├── OPTIMIZATIONS.md
│       ├── LATENCY_IMPROVEMENT_{PLAN,RESULTS}.md
│       ├── plots/
│       └── setup.sh
├── Install.md                      # environment + tool setup notes
└── README.md
```

## Quick start — training

```bash
cd Training/
conda env create -f environment.yml
conda activate qml

# Train the hybrid VAE (quantum encoder + classical decoder)
python training.py --model-type hybrid_vae --epochs 100 --batch-size 1024

# Train the QAE (quantum autoencoder, trash-qubit reconstruction score)
python training.py --model-type qae         --epochs 100 --batch-size 1024
```

Evaluation (ROC curves, TPR at FPR = 10⁻⁵, anomaly-score histograms):

```bash
python eval.py --model-type hybrid_vae
python eval.py --model-type qae
```

Model checkpoints, plots, and metrics are written to `Training/outputs/`.

## Quick start — HLS synthesis

Each model has an independent, self-contained Vitis HLS firmware tree. Both
share the same `tn4ad` HLS scaffold (top-level function `tn4ad`) and the same
AXI-Stream signature.

```bash
cd HLS/qae/firmware/shared/tn4ad/
source ../../../setup.sh          # picks up Vitis HLS 2023.1
make csim                         # bit-exact regression vs C++ SW reference
make csynth                       # HLS synthesis → resource + latency reports
make cosim                        # RTL/C co-simulation (slow)
make export_ip                    # emit IP zip
```

Same recipe for `HLS/hybrid_vae/`. See each tree's `OPTIMIZATIONS.md` for the
per-pragma latency/area log.

## Results snapshot

Ato4l signal, 2 M background events, embedded thresholds (FPR = 10⁻⁵ on the
background test set):

| Model         | AUC   | TPR @ FPR=1e-5 | HLS latency (Alveo U200 @ 5.5 ns) |
|---------------|-------|----------------|-----------------------------------|
| `hybrid_vae`  | 0.88  | ~5%            | ~6.09 µs / event (T3=1, no DATAFLOW) |
| `qae`         | 0.87  | ~5%            | ~0.47 µs / event (DATAFLOW II=85, steady state) |

Both fit inside a single SLR of the U200 with WNS ≥ 0 at the 5.5 ns target
clock. Detailed synthesis logs are in each tree's `OPTIMIZATIONS.md`.

## Data

Training uses the ATLAS-style 4-lepton HL-LHC anomaly detection release
(56 features per event: MET + up to 4 electrons + 4 muons + 10 jets). The
default path in `Training/training.py` points to a NERSC CFS location; set
`--data /path/to/background_for_training.h5` to override.

## Citation

If you use this code or the trained models, please cite the paper (bibtex to
appear on publication).

## License

See `LICENSE`.
