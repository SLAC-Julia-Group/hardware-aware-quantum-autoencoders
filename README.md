# Hardware-Aware Quantum Autoencoders

Hybrid quantum–classical autoencoders for anomaly detection at the 40 MHz LHC trigger.

Reference: paper (bibtex to appear on publication).

---

## Structure

```
hardware-aware-quantum-autoencoders/
├── Training/       # PyTorch training + evaluation
└── HLS/            # C++ HLS code (Vitis HLS 2023.1, Alveo U200)
```

### `Training/`

PyTorch training and evaluation for the two paper models:

- `models/hybrid_vae.py` — `HybridVAECorrelator`: quantum encoder (56 → 32) + classical MLP decoder + latent scorer.
- `models/qae.py` — `QAEFast`: trash-qubit quantum autoencoder (1-4-4-5-5 partition, depth 1, RX-only). Also exports the shared `normalize_features()` physics normalizer.
- `train_hybrid_vae.py` / `train_qae.py` — per-model training scripts.
- `eval.py` — evaluate a checkpoint on background + 4 BSM signals (auto-detects model type).

### `HLS/`

Vitis HLS 2023.1 kernels for both models, targeting the Xilinx Alveo U200 (`xcu200-fsgd2104-2-e`) at a 5.5 ns clock. Each model ships as an `include/` + `src/` pair — drop them into a `tn4ad`-style HLS project. Top-level function is `tn4ad` in `src/QML_QAE.cc`.

- `hybrid_vae/` — end-to-end latency ≈ 6.09 µs / event.
- `qae/` — DATAFLOW II = 85 cycles, steady-state ≈ 0.47 µs / event.

---

## Installation

See `Install.md` for the creation of the python environment.
Required:

- PyTorch (training + evaluation)
- PennyLane (quantum circuit simulation)
- Vitis HLS 2023.1 (only for FPGA synthesis)
