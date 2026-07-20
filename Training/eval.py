"""eval.py — Evaluate a trained QAE or Hybrid VAE checkpoint on background + 4 BSM signals.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))

import h5py
import numpy as np
import sklearn.metrics as sk
import torch

from qae import QAEFast, normalize_features
from hybrid_vae import HybridVAECorrelator

SIGNAL_FILES = {
    "A→4ℓ":       "Ato4l_lepFilter_13TeV.h5",
    "h±→τν":      "hChToTauNu_13TeV_PU20.h5",
    "h⁰→ττ":      "hToTauTau_13TeV_PU20.h5",
    "LQ→bτ":      "leptoquark_LOWMASS_lepFilter_13TeV.h5",
}


def load_events(h5_path: str, start: int = 0, n: int | None = None) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        arr = f["Particles"]
        end = min(start + n, len(arr)) if n else len(arr)
        return normalize_features(np.asarray(arr[start:end]))


@torch.no_grad()
def encode_qae(model: QAEFast, x_np: np.ndarray, device, batch: int = 1024) -> np.ndarray:
    """Return the per-wire (N, 9) trash probability matrix."""
    out = []
    for s in range(0, len(x_np), batch):
        xb = torch.tensor(x_np[s:s + batch], dtype=torch.float64, device=device)
        out.append(model.per_wire_trash_prob(xb).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def encode_hybrid_vae(model: HybridVAECorrelator, x_np: np.ndarray, device,
                      batch: int = 512) -> np.ndarray:
    """Return the (N, 3) latent mean matrix."""
    out = []
    for s in range(0, len(x_np), batch):
        xb = torch.tensor(x_np[s:s + batch], dtype=torch.float64, device=device)
        z_mean, _, _ = model.encode(xb)
        out.append(z_mean.cpu().numpy())
    return np.concatenate(out)


def print_metrics(name: str, bg_scores: np.ndarray, sig_scores: np.ndarray):
    y = np.r_[np.zeros(len(bg_scores)), np.ones(len(sig_scores))]
    sc = np.r_[bg_scores, sig_scores]
    auc = sk.roc_auc_score(y, sc)
    thr_1em5 = float(np.quantile(bg_scores, 1 - 1e-5))
    tpr_1em5 = float((sig_scores >= thr_1em5).mean())
    thr_1em4 = float(np.quantile(bg_scores, 1 - 1e-4))
    tpr_1em4 = float((sig_scores >= thr_1em4).mean())
    thr_1em3 = float(np.quantile(bg_scores, 1 - 1e-3))
    tpr_1em3 = float((sig_scores >= thr_1em3).mean())
    print(f"  {name:>8s}  AUC={auc:.4f}  TPR@1e-3={tpr_1em3*100:6.3f}%  "
          f"TPR@1e-4={tpr_1em4*100:6.3f}%  TPR@1e-5={tpr_1em5*100:6.3f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bg-h5", required=True)
    ap.add_argument("--sig-dir", required=True,
                    help="Directory containing the four BSM signal .h5 files")
    ap.add_argument("--bg-test-start", type=int, default=2_000_000,
                    help="Default: idx 2M for both QAE and Hybrid VAE — the 2M "
                         "held-out background slice, fully disjoint from training.")
    ap.add_argument("--bg-test-n",     type=int, default=2_000_000)
    args = ap.parse_args()

    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    is_qae = ("mu" in ck and "isig" in ck)
    print(f"Detected model: {'QAE (Fast)' if is_qae else 'Hybrid VAE (Correlator d3)'}")

    if is_qae:
        model = QAEFast().to(device)
        model.load_state_dict(ck["model_state_dict"]); model.eval()
        mu, isig = np.asarray(ck["mu"]), np.asarray(ck["isig"])
    else:
        model = HybridVAECorrelator().to(device)
        model.load_state_dict(ck["model_state_dict"]); model.eval()
    bg_start, bg_n = args.bg_test_start, args.bg_test_n

    # ---- Background scoring ------------------------------------------------
    print(f"Loading bg-test: idx [{bg_start}, {bg_start + bg_n})")
    x_bg = load_events(args.bg_h5, bg_start, bg_n)
    if is_qae:
        p_bg = encode_qae(model, x_bg, device)
        bg_scores = QAEFast.anomaly_score(p_bg, mu, isig)
    else:
        z_bg = encode_hybrid_vae(model, x_bg, device)
        bg_scores = HybridVAECorrelator.anomaly_score_ckl(z_bg)

    # ---- Per-signal scoring + metrics --------------------------------------
    print(f"\n{'signal':>8s}  {'AUC':>6s}  {'TPR@1e-3':>9s}  {'TPR@1e-4':>9s}  {'TPR@1e-5':>9s}")
    print("  " + "-" * 62)
    for name, fname in SIGNAL_FILES.items():
        x_sig = load_events(str(Path(args.sig_dir) / fname))
        if is_qae:
            p_sig = encode_qae(model, x_sig, device)
            sig_scores = QAEFast.anomaly_score(p_sig, mu, isig)
        else:
            z_sig = encode_hybrid_vae(model, x_sig, device)
            sig_scores = HybridVAECorrelator.anomaly_score_ckl(z_sig)
        print_metrics(name, bg_scores, sig_scores)


if __name__ == "__main__":
    main()
