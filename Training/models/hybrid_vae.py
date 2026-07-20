"""hybrid_vae.py — Quantum-Classical Hybrid Variational Autoencoder (Correlator d3).


"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml

from qae import normalize_features            # reuses the same physics normalization

# ---------------------------------------------------------------------------
# Particle → feature-index tables (identical to qae.py; duplicated here so
# hybrid_vae.py is self-contained if the reader is only reading this file).
# ---------------------------------------------------------------------------
_MET_IDX  = [(0,  None, 1)]
_ELE_IDX  = [(2, 6, 10), (3, 7, 11), (4, 8, 12), (5, 9, 13)]
_MU_IDX   = [(14, 18, 22), (15, 19, 23), (16, 20, 24), (17, 21, 25)]
_JET0_IDX = [(26+k, 36+k, 46+k) for k in range(5)]
_JET1_IDX = [(31+k, 41+k, 51+k) for k in range(5)]


# ---------------------------------------------------------------------------
# Quantum sub-block (depth-3, CNOT chain, per-block observables)
# ---------------------------------------------------------------------------
def _encode(x: torch.Tensor, particle_slots: Sequence, has_eta: bool):
    """Per-particle data encoding: (has_eta ? RX(η)) · RY(pt) · RZ(φ)."""
    for k, (pt_i, eta_i, phi_i) in enumerate(particle_slots):
        if has_eta:
            qml.RX(x[..., eta_i], wires=k)
        qml.RY(x[..., pt_i], wires=k)
        qml.RZ(x[..., phi_i], wires=k)


def _entangling_layer(n_wires: int, weights_layer: torch.Tensor,
                      n_ry_wires: int):
    """One repeated layer: trainable RX on every wire, RY on the first n_ry_wires,
    then a nearest-neighbor CNOT chain (skipped for n_wires == 1)."""
    for k in range(n_wires):
        qml.RX(weights_layer[k], wires=k)
    for k in range(n_ry_wires):
        qml.RY(weights_layer[n_wires + k], wires=k)
    for k in range(n_wires - 1):
        qml.CNOT(wires=[k, k + 1])


def _make_block_qnode(n_wires: int, particle_slots: Sequence, has_eta: bool,
                      n_ry_wires: int, measurement_kinds: Sequence,
                      depth: int = 3, device: str = "default.qubit"):
    """Build a torch-interfaced qnode for one Hybrid-VAE block.

    Args:
      n_wires: 1 (MET), 4 (leptons), or 5 (jets).
      particle_slots: (pt, eta, phi) index tuples, len == n_wires.
      has_eta: MET has no η, everything else does.
      n_ry_wires: how many wires get an RY per layer (parameterizes the
                  "richer" leptons blocks; 0 for jet blocks in the paper).
      measurement_kinds: list of observables to measure; each item is one of
        ('Z', wire), ('X', wire), ('Y', wire),
        ('ZZ', wire_a, wire_b), ('XX', wire_a, wire_b).
      depth: number of trainable+entangler layers (3 for the paper).
    """
    dev = qml.device(device, wires=n_wires)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, weights):
        _encode(x, particle_slots, has_eta)
        n_per_layer = n_wires + n_ry_wires
        for d in range(depth):
            _entangling_layer(n_wires, weights[d * n_per_layer:(d + 1) * n_per_layer], n_ry_wires)

        obs = []
        for m in measurement_kinds:
            kind = m[0]
            if kind == "Z": obs.append(qml.expval(qml.PauliZ(m[1])))
            elif kind == "X": obs.append(qml.expval(qml.PauliX(m[1])))
            elif kind == "Y": obs.append(qml.expval(qml.PauliY(m[1])))
            elif kind == "ZZ": obs.append(qml.expval(qml.PauliZ(m[1]) @ qml.PauliZ(m[2])))
            elif kind == "XX": obs.append(qml.expval(qml.PauliX(m[1]) @ qml.PauliX(m[2])))
            else: raise ValueError(f"unknown observable: {m}")
        return obs
    return circuit


class HybridVAEBlock(nn.Module):
    """One depth-3 quantum sub-block of the Hybrid VAE."""
    def __init__(self, n_wires: int, particle_slots, has_eta: bool,
                 n_ry_wires: int, measurement_kinds,
                 depth: int = 3, device: str = "default.qubit"):
        super().__init__()
        self.depth = depth
        n_per_layer = n_wires + n_ry_wires
        self.weights = nn.Parameter(0.1 * torch.randn(depth * n_per_layer, dtype=torch.float64))
        self._qnode = _make_block_qnode(
            n_wires, particle_slots, has_eta, n_ry_wires, measurement_kinds, depth, device
        )
        self.n_out = len(measurement_kinds)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack(list(self._qnode(x, self.weights)), dim=-1)


# ---------------------------------------------------------------------------
# Full Hybrid VAE (Correlator d3): quantum encoder + classical MLP + decoder
# ---------------------------------------------------------------------------
class HybridVAECorrelator(nn.Module):
    """Paper's deployed Hybrid VAE (Correlator d3)."""
    INPUT_DIM  = 56
    HIDDEN_DIM = 16
    LATENT_DIM = 3
    ENCODER_QUANTUM_DIM = 32   # sum of per-block measurement counts

    def __init__(self, device: str = "default.qubit"):
        super().__init__()
        # Measurement kinds per block (see module docstring for the totals).
        met_obs   = [("Z", 0), ("X", 0), ("Y", 0)]                              #  3
        ele_obs   = [("Z", k) for k in range(4)] + [("X", k) for k in range(4)] #  8
        mu_obs    = ele_obs                                                     #  8
        jet0_obs  = [("Z", k) for k in range(5)] + [("ZZ", 3, 4), ("XX", 3, 4)] #  7
        jet1_obs  = [("Z", k) for k in range(5)] + [("ZZ", 3, 4)]               #  6

        self.met  = HybridVAEBlock(1, _MET_IDX,  False, n_ry_wires=1, measurement_kinds=met_obs,  device=device)
        self.ele  = HybridVAEBlock(4, _ELE_IDX,  True,  n_ry_wires=4, measurement_kinds=ele_obs,  device=device)
        self.mu   = HybridVAEBlock(4, _MU_IDX,   True,  n_ry_wires=4, measurement_kinds=mu_obs,   device=device)
        self.jet0 = HybridVAEBlock(5, _JET0_IDX, True,  n_ry_wires=0, measurement_kinds=jet0_obs, device=device)
        self.jet1 = HybridVAEBlock(5, _JET1_IDX, True,  n_ry_wires=0, measurement_kinds=jet1_obs, device=device)
        assert (self.met.n_out + self.ele.n_out + self.mu.n_out
                + self.jet0.n_out + self.jet1.n_out) == self.ENCODER_QUANTUM_DIM

        # Classical head: 32 → 16 (ReLU) → parallel (mean, log-var) → 3-D.
        self.dense = nn.Linear(self.ENCODER_QUANTUM_DIM, self.HIDDEN_DIM)
        self.mean  = nn.Linear(self.HIDDEN_DIM, self.LATENT_DIM)
        self.logv  = nn.Linear(self.HIDDEN_DIM, self.LATENT_DIM)

        # Decoder (used only during training). Symmetric to encoder.
        self.dec1  = nn.Linear(self.LATENT_DIM, self.HIDDEN_DIM)
        self.dec2  = nn.Linear(self.HIDDEN_DIM, self.ENCODER_QUANTUM_DIM)
        self.dec3  = nn.Linear(self.ENCODER_QUANTUM_DIM, self.INPUT_DIM)

    # -- Encoder path (this is the only piece that is FPGA-deployed) ---------
    def encode(self, x: torch.Tensor):
        q = torch.cat([self.met(x), self.ele(x), self.mu(x), self.jet0(x), self.jet1(x)], dim=-1)
        h = F.relu(self.dense(q))
        return self.mean(h), self.logv(h), q

    def reparameterize(self, mu, logv):
        return mu + torch.exp(0.5 * logv) * torch.randn_like(mu)

    def decode(self, z):
        return self.dec3(F.relu(self.dec2(F.relu(self.dec1(z)))))

    def forward(self, x: torch.Tensor):
        z_mean, z_logv, _ = self.encode(x)
        z = self.reparameterize(z_mean, z_logv)
        return self.decode(z), z_mean, z_logv

    # -- Loss (masked MSE + β·KL) --------------------------------------------
    @staticmethod
    def loss_fn(x, reconstruction, z_mean, z_logv, beta: float):
        """VAE ELBO with cyclic β. Masked MSE zeroes out padded (absent) particles."""
        mask = (x != 0).float()
        recon = F.mse_loss(mask * x, mask * reconstruction, reduction="mean")
        kl = -0.5 * torch.sum(1 + z_logv - z_mean.pow(2) - z_logv.exp(), dim=1).mean()
        return (1 - beta) * recon + beta * kl, recon, kl

    # -- Anomaly score (intrinsic; no fit set needed) ------------------------
    @staticmethod
    def anomaly_score_ckl(z_mean: np.ndarray) -> np.ndarray:
        """CKL = mean(z_mean²) per event. Bg is pushed toward the prior origin
        by the KL term at training time; anomalies land farther from it."""
        return np.mean(z_mean ** 2, axis=1)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    m = HybridVAECorrelator()
    n_q = sum(p.numel() for n, p in m.named_parameters()
              if n.endswith(".weights"))
    n_c = sum(p.numel() for n, p in m.named_parameters()
              if not n.endswith(".weights"))
    print(f"Hybrid VAE (Correlator d3): {n_q} quantum + {n_c} classical = {n_q + n_c} total parameters")
    x = normalize_features(np.random.uniform(0, 100, (4, 56)))
    x_t = torch.tensor(x, dtype=torch.float64)
    z_mean, z_logv, q = m.encode(x_t)
    print(f"Encoder outputs: quantum q={q.shape}, z_mean={z_mean.shape}, z_logv={z_logv.shape}")
