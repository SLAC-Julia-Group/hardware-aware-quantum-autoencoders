"""train_hybrid_vae.py — Reproduce the paper's Hybrid VAE (Correlator d3) training.
"""
from __future__ import annotations
import argparse, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from hybrid_vae import HybridVAECorrelator
from qae import normalize_features


def load_bg(h5_path: str, start: int, n: int) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        return normalize_features(np.asarray(f["Particles"][start:start + n]))


def cyclic_beta(epoch: int, cycle_length: int, min_beta: float, max_beta: float) -> float:
    """Linear sweep from min_beta to max_beta over each cycle_length epochs."""
    phase = (epoch % cycle_length) / max(cycle_length - 1, 1)
    return min_beta + phase * (max_beta - min_beta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg-h5", required=True)
    ap.add_argument("--out-dir", default="results/hybrid_vae")
    ap.add_argument("--train-pool-start", type=int, default=0)
    ap.add_argument("--train-pool-n",     type=int, default=2_000_000)
    ap.add_argument("--val-fraction",     type=float, default=0.10)
    ap.add_argument("--epochs",           type=int, default=100)
    ap.add_argument("--batch-size",       type=int, default=512)
    ap.add_argument("--lr",               type=float, default=1e-4)
    ap.add_argument("--stop-patience",    type=int, default=15)
    ap.add_argument("--cycle-length",     type=int, default=10)
    ap.add_argument("--min-beta",         type=float, default=0.1)
    ap.add_argument("--max-beta",         type=float, default=0.8)
    ap.add_argument("--seed",             type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading bg pool: idx [{args.train_pool_start}, "
          f"{args.train_pool_start + args.train_pool_n})")
    x_all = torch.tensor(load_bg(args.bg_h5, args.train_pool_start, args.train_pool_n))
    n_val = int(len(x_all) * args.val_fraction)
    n_train = len(x_all) - n_val
    g = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = random_split(TensorDataset(x_all), [n_train, n_val], generator=g)
    print(f"Random split: train={n_train:,}  val={n_val:,}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)

    model = HybridVAECorrelator().to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters())}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val, no_improve, best_state = float("inf"), 0, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        beta = cyclic_beta(epoch - 1, args.cycle_length, args.min_beta, args.max_beta)

        model.train()
        t_loss = t_recon = t_kl = 0.0; nb = 0
        for (b,) in train_loader:
            b = b.to(device)
            opt.zero_grad()
            recon, z_mean, z_logv = model(b)
            loss, r, k = HybridVAECorrelator.loss_fn(b, recon, z_mean, z_logv, beta)
            loss.backward(); opt.step()
            t_loss += loss.item(); t_recon += r.item(); t_kl += k.item(); nb += 1
        train_loss = t_loss / nb

        model.eval()
        v_loss = 0.0; vn = 0
        with torch.no_grad():
            for (b,) in val_loader:
                b = b.to(device)
                recon, z_mean, z_logv = model(b)
                loss, _, _ = HybridVAECorrelator.loss_fn(b, recon, z_mean, z_logv, beta)
                v_loss += loss.item(); vn += 1
        val_loss = v_loss / vn

        print(f"Ep {epoch:3d}/{args.epochs}: train={train_loss:.5f} "
              f"(recon={t_recon/nb:.5f}, kl={t_kl/nb:.5f}) val={val_loss:.5f} beta={beta:.3f}",
              flush=True)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.stop_patience:
                print(f"Early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Training done in {time.time() - t0:.1f}s. Best val loss: {best_val:.5f}")

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "cfg": vars(args), "best_val": best_val,
    }, out_dir / "hybrid_vae.pt")
    print(f"Saved to {out_dir / 'hybrid_vae.pt'}")


if __name__ == "__main__":
    main()
