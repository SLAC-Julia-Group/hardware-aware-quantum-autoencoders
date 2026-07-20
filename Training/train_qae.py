"""train_qae_fast.py — Reproduce the paper's QAE (Fast) training.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split, Subset

from qae import QAEFast, normalize_features


def load_bg(h5_path: str, start: int, n: int) -> np.ndarray:
    """Load and physics-normalize `n` background events starting at index `start`."""
    with h5py.File(h5_path, "r") as f:
        return normalize_features(np.asarray(f["Particles"][start:start + n]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg-h5", required=True, help="Path to background_for_training.h5")
    ap.add_argument("--out-dir", default="results/qae_fast")
    ap.add_argument("--train-pool-start", type=int, default=0)
    ap.add_argument("--train-pool-n",     type=int, default=2_000_000)
    ap.add_argument("--val-fraction",     type=float, default=0.10)
    ap.add_argument("--epochs",           type=int, default=25)
    ap.add_argument("--batch-size",       type=int, default=1024)
    ap.add_argument("--lr",               type=float, default=1e-3)
    ap.add_argument("--stop-patience",    type=int, default=5)
    ap.add_argument("--lr-patience",      type=int, default=2)
    ap.add_argument("--seed",             type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading bg pool: idx [{args.train_pool_start}, "
          f"{args.train_pool_start + args.train_pool_n})")
    x_all = torch.tensor(load_bg(args.bg_h5, args.train_pool_start, args.train_pool_n))
    n_val   = int(len(x_all) * args.val_fraction)
    n_train = len(x_all) - n_val
    g = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = random_split(TensorDataset(x_all), [n_train, n_val], generator=g)
    print(f"Random split (seed={args.seed}): train={n_train:,}  val={n_val:,}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)

    model = QAEFast().to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters())}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=args.lr_patience, min_lr=1e-6
    )

    best_val, no_improve, best_state = float("inf"), 0, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tl, nb = 0.0, 0
        for (b,) in train_loader:
            b = b.to(device)
            opt.zero_grad()
            loss = model.loss_background(b)
            loss.backward(); opt.step()
            tl += loss.item(); nb += 1
        train_loss = tl / max(nb, 1)

        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for (b,) in val_loader:
                b = b.to(device)
                vl += model.loss_background(b).item(); vn += 1
        val_loss = vl / max(vn, 1)
        sched.step(val_loss)
        print(f"Ep {epoch:3d}/{args.epochs}: train={train_loss:.5f} val={val_loss:.5f} "
              f"lr={opt.param_groups[0]['lr']:.2e}", flush=True)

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

    # ---- Fit anomaly-score calibration (μ, σ) on the random 200k val slice --
    model.eval()
    with torch.no_grad():
        p_val = torch.cat([model.per_wire_trash_prob(b.to(device)).cpu()
                           for (b,) in val_loader], dim=0).numpy()
    mu = p_val.mean(axis=0)
    isig = 1.0 / (p_val.std(axis=0) + 1e-9)
    print(f"Calibration μ  ({len(p_val):,} val events): {mu.round(5).tolist()}")
    print(f"Calibration 1/σ:                             {isig.round(2).tolist()}")

    # ---- Save --------------------------------------------------------------
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "mu": mu, "isig": isig,
        "cfg": vars(args), "best_val": best_val,
    }, out_dir / "qae_fast.pt")
    print(f"Saved to {out_dir / 'qae_fast.pt'}")


if __name__ == "__main__":
    main()
