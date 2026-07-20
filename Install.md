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

Required only for the `HLS/*/` firmware trees:

- **Vitis HLS 2023.1** (tested version). Later versions likely work but timing
  numbers were reported against 2023.1.
- Target device: **Xilinx Alveo U200** (`xcu200-fsgd2104-2-e`), 5.5 ns clock.

Source the environment before running synthesis:

```bash
source /opt/Xilinx/Vitis_HLS/2023.1/settings64.sh   # adjust to your install
# or use the shim included in each tree:
source HLS/qae/setup.sh
```

Then from a firmware tree:

```bash
cd HLS/qae/firmware/shared/tn4ad/
make csim       # bit-exact vs C++ SW reference (fast)
make csynth     # HLS synthesis: latency + resource reports
make cosim      # RTL/C cosim (slow, verifies pipelined RTL)
make export_ip  # emit .zip IP for Vivado
```

Reports land in `firmware/build/tn4ad_prj/solution1/syn/report/`.

## CPU C++ reference (optional)

Each HLS tree ships with a plain C++ software reference kernel used for csim
regression. To build and run it standalone:

```bash
g++ -O3 -std=c++17 \
    -I HLS/qae/firmware/shared/tn4ad/include \
    HLS/qae/firmware/shared/tn4ad/src/qae_inference_ref.cpp \
    <your_driver>.cpp -o qae_sw
```

The reference takes a length-56 double-precision physics feature vector and
returns a scalar anomaly score.
