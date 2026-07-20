"""qae.py — Quantum Autoencoder (Fast) model as deployed in the paper.

"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import pennylane as qml

# ---------------------------------------------------------------------------
# Physics normalization
# ---------------------------------------------------------------------------
PT_LOG_MAX = 8.0
ETA_MAX = 3.0
PI = math.pi


def normalize_features(x: np.ndarray) -> np.ndarray:
    """Map raw (56-feature) CMS Open-Data-ADC2021 events to circuit-ready angles.

    Feature layout: [MET pt, MET φ, 4× ele pt, 4× ele η, 4× ele φ,
                     4× μ pt,  4× μ η,  4× μ φ,
                     10× jet pt, 10× jet η, 10× jet φ]  (56 total)

    Mapping (fixed, non-data-driven):
      pt  → π · clip(log(pt + 1) / 8, 0, 1)
      η   → π · clip(η / 3, −1, 1)
      φ   → clip(φ, −π, π)
    """
    x = x.astype(np.float64).copy()
    PT_IDX  = [0]  + list(range(2, 6))   + list(range(14, 18)) + list(range(26, 36))
    ETA_IDX = list(range(6, 10))          + list(range(18, 22)) + list(range(36, 46))
    PHI_IDX = [1]  + list(range(10, 14))  + list(range(22, 26)) + list(range(46, 56))
    x[..., PT_IDX]  = np.clip(np.log(np.maximum(x[..., PT_IDX], 1e-6) + 1) / PT_LOG_MAX,
                              0, 1) * PI
    x[..., ETA_IDX] = np.clip(x[..., ETA_IDX] / ETA_MAX, -1, 1) * PI
    x[..., PHI_IDX] = np.clip(x[..., PHI_IDX], -PI, PI)
    return x


# Particle → (pt, eta, phi) feature indices for each sub-block.
_MET_IDX  = [(0,  None, 1)]                                          # 1 particle
_ELE_IDX  = [(2, 6, 10), (3, 7, 11), (4, 8, 12), (5, 9, 13)]         # 4 particles
_MU_IDX   = [(14, 18, 22), (15, 19, 23), (16, 20, 24), (17, 21, 25)]
_JET0_IDX = [(26+k, 36+k, 46+k) for k in range(5)]                   # jets 0..4
_JET1_IDX = [(31+k, 41+k, 51+k) for k in range(5)]                   # jets 5..9


# ---------------------------------------------------------------------------
# Quantum sub-block (depth-1, RX-only, no re-upload, trainable-δ CRX ring)
# ---------------------------------------------------------------------------
def _make_block_qnode(n_wires: int, particle_slots: Sequence, has_eta: bool,
                      device: str = "default.qubit"):
    """Build a torch-interfaced PennyLane qnode for one particle-type block.

    Circuit (depth=1, no data re-upload):
      1. Initial data encoding per particle:
           for wire k: (has_eta ? RX(η_k)) · RY(pt_k) · RZ(φ_k)
      2. One layer of trainable RX(θ_k) per wire.
      3. If n_wires > 1: CRX(π/2 + δ) ring entangler.

    Args:
      n_wires: number of qubits in this block (1, 4, or 5).
      particle_slots: list of (pt_idx, eta_idx, phi_idx) tuples, len == n_wires.
      has_eta: False for MET (which has no η measurement), True otherwise.
      device: PennyLane device name.

    Returns:
      A qnode taking (x[56], weights[n_wires], delta_scalar) and returning
      ⟨Z⟩ on every wire.
    """
    dev = qml.device(device, wires=n_wires)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, weights, delta):
        # 1. Initial data encoding (only once — "no re-upload")
        for k, (pt_i, eta_i, phi_i) in enumerate(particle_slots):
            if has_eta:
                qml.RX(x[..., eta_i], wires=k)
            qml.RY(x[..., pt_i], wires=k)
            qml.RZ(x[..., phi_i], wires=k)
        # 2. Trainable RX layer
        for k in range(n_wires):
            qml.RX(weights[k], wires=k)
        # 3. Trainable-δ CRX ring (skip for 1-qubit block)
        if n_wires > 1:
            angle = math.pi / 2 + delta
            for k in range(n_wires):
                qml.CRX(angle, wires=[k, (k + 1) % n_wires])
        return [qml.expval(qml.PauliZ(k)) for k in range(n_wires)]
    return circuit


class QAEBlock(nn.Module):
    """One sub-block of the QAE. Trainable: n_wires RX angles + 1 δ scalar."""
    def __init__(self, n_wires: int, particle_slots: Sequence,
                 has_eta: bool, has_entangler: bool = True,
                 device: str = "default.qubit"):
        super().__init__()
        self.n_wires = n_wires
        self.has_entangler = has_entangler and n_wires > 1
        # Number of trash wires = ⌈0.4 · n_wires⌉  (block-local convention).
        self.n_trash = int(math.ceil(0.4 * n_wires))
        # Trash wires are the LAST self.n_trash wires of the block (in v4 convention).
        self.trash_wires = list(range(n_wires - self.n_trash, n_wires))
        # Trainable parameters: small init to keep the circuit near identity at t=0.
        self.weights = nn.Parameter(0.1 * torch.randn(n_wires, dtype=torch.float64))
        # Trainable δ: added to π/2 for the CRX ring. Zero-init.
        self.delta   = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self._qnode  = _make_block_qnode(n_wires, particle_slots, has_eta, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-wire trash excitation probabilities: p_i = (1 − ⟨Z_i⟩)/2."""
        z = torch.stack(list(self._qnode(x, self.weights, self.delta[0])), dim=-1)
        p = 0.5 * (1.0 - z)                                          # (batch, n_wires)
        return p[..., self.trash_wires]                              # (batch, n_trash)


# ---------------------------------------------------------------------------
# Full QAE (Fast) model — 5 blocks, S6 anomaly score
# ---------------------------------------------------------------------------
class QAEFast(nn.Module):
    """The paper's deployed QAE (Fast) model. 23 trainable quantum parameters."""
    N_TRASH = 9   # 1 (MET) + 2 (ele) + 2 (mu) + 2 (jet0) + 2 (jet1)

    def __init__(self, device: str = "default.qubit"):
        super().__init__()
        self.met  = QAEBlock(1, _MET_IDX,  has_eta=False, has_entangler=False, device=device)
        self.ele  = QAEBlock(4, _ELE_IDX,  has_eta=True,                       device=device)
        self.mu   = QAEBlock(4, _MU_IDX,   has_eta=True,                       device=device)
        self.jet0 = QAEBlock(5, _JET0_IDX, has_eta=True,                       device=device)
        self.jet1 = QAEBlock(5, _JET1_IDX, has_eta=True,                       device=device)

    def per_wire_trash_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 9-dim per-wire trash excitation probabilities per event.
        Order: [met, ele_t0, ele_t1, mu_t0, mu_t1, jet0_t0, jet0_t1, jet1_t0, jet1_t1]."""
        return torch.cat([self.met(x), self.ele(x), self.mu(x),
                          self.jet0(x), self.jet1(x)], dim=-1)

    def loss_background(self, x: torch.Tensor) -> torch.Tensor:
        """Training objective: minimize mean per-wire P(|1⟩) on background events."""
        return self.per_wire_trash_prob(x).mean()

    @staticmethod
    def anomaly_score(p_trash: np.ndarray, mu: np.ndarray, isig: np.ndarray) -> np.ndarray:
        """S6 head: sum of top-2 positive per-wire z-scores.
        Inputs:
          p_trash: (N, 9) per-wire trash probabilities from `per_wire_trash_prob`.
          mu, isig: (9,) background statistics fit on a held-out background set
                    (isig = 1 / σ).
        """
        z = np.clip((p_trash - mu) * isig, 0.0, None)
        top2_idx = np.argpartition(-z, kth=1, axis=1)[:, :2]
        return np.take_along_axis(z, top2_idx, axis=1).sum(axis=1)


if __name__ == "__main__":
    # Sanity check: build the model and encode a random batch.
    torch.set_default_dtype(torch.float64)
    m = QAEFast()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"QAE (Fast) built. Trainable parameters: {n_params}")   # → 23
    x = normalize_features(np.random.uniform(0, 100, (4, 56)))
    x_t = torch.tensor(x, dtype=torch.float64)
    p = m.per_wire_trash_prob(x_t).detach().numpy()
    print(f"Per-wire trash probabilities: shape {p.shape}, e.g. {p[0].round(4)}")
