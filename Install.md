# Installation steps with conda environment


### 1) Create conda environment

```
conda create -n "qml" python=3.10
conda activate qml
```

### 2) Install PyTorch

```
pip install torch
```

For GPU acceleration, check your CUDA version with `nvidia-smi` and install the matching torch build from https://pytorch.org.

### 3) Install remaining Python dependencies

```
cd Training/
pip install -r requirements.txt
```

Or, if you prefer conda:

```
conda env update -f Training/environment.yml
```

Key packages: `pennylane`, `numpy`, `scipy`, `scikit-learn`, `h5py`, `matplotlib`, `tqdm`.

### 4) Data

Download the 4-lepton HL-LHC anomaly dataset (`background_for_training.h5` + `Ato4l_lepFilter_13TeV.h5`) and point `--data` at it:

```
python training.py --model-type qae --data /path/to/background_for_training.h5
```

### 5) Vitis HLS (only for FPGA synthesis)

Required only for the `HLS/*/` kernels:

- **Vitis HLS 2023.1** (tested version). Later versions likely work.
- Target device: **Xilinx Alveo U200** (`xcu200-fsgd2104-2-e`), 5.5 ns clock.

Source the environment before running synthesis:

```
source /opt/Xilinx/Vitis_HLS/2023.1/settings64.sh
```

Each `HLS/<model>/` folder contains `include/` and `src/` — drop them into your own Vitis HLS project. Top-level function is `tn4ad` in `src/QML_QAE.cc`; `src/Test.cc` diffs the HLS output against the CPU reference (`src/*_inference_ref.cpp`) for bit-exact csim regression.
