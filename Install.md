# Install

## Python environment (training + evaluation)

Two options — pick whichever is available:

### Option A — conda

```bash
cd Training/
conda env create -f environment.yml
conda activate qml
```

### Option B — pip / venv

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r Training/requirements.txt
```

Python 3.10+ is expected. Key deps: `torch`, `pennylane`, `numpy`, `scipy`,
`scikit-learn`, `h5py`, `matplotlib`, `tqdm`.

## Data

Get the 4-lepton HL-LHC anomaly dataset (background_for_training.h5 +
Ato4l_lepFilter_13TeV.h5). Any location works — pass the paths on the CLI:

```bash
python training.py --model-type qae \
    --data /path/to/background_for_training.h5
```

## Vitis HLS (FPGA synthesis)

Required only for the `HLS/*/` kernels:

- **Vitis HLS 2023.1** (tested version). Later versions likely work but timing
  numbers were reported against 2023.1.
- Target device: **Xilinx Alveo U200** (`xcu200-fsgd2104-2-e`), 5.5 ns clock.

Source the Vitis HLS environment:

```bash
source /opt/Xilinx/Vitis_HLS/2023.1/settings64.sh   # adjust to your install
```

Each `HLS/<model>/` folder contains just `include/` and `src/` — drop them
into your own Vitis HLS project. The top-level function is `tn4ad` in
`src/QML_QAE.cc`. `src/Test.cc` is a testbench that diffs the HLS output
against the CPU reference (`src/*_inference_ref.cpp`) for bit-exact csim
regression.

## CPU C++ reference (optional)

Each HLS folder ships with a plain C++ software reference kernel. To build
and run it standalone:

```bash
g++ -O3 -std=c++17 \
    -I HLS/qae/include \
    HLS/qae/src/qae_inference_ref.cpp \
    <your_driver>.cpp -o qae_sw
```

The reference takes a length-56 double-precision physics feature vector and
returns a scalar anomaly score.
