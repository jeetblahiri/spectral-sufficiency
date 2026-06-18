"""Train the B2 content/style factorization prototype. Logs everything to the run dir.

  PYTHONPATH=. python -u scripts/train_b2.py --cache artifacts/cache/b2_pool \
      --run artifacts/b2/run1 --steps 2000
"""
from __future__ import annotations

import argparse

from eegfm.train.factorize import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda_style", type=float, default=0.5)
    ap.add_argument("--lambda_adv", type=float, default=0.3)
    ap.add_argument("--sim_w", type=float, default=25.0, help="VICReg invariance weight")
    ap.add_argument("--no_condition", action="store_true",
                    help="do NOT FiLM-condition z_content on z_state (z_state stays a parallel latent)")
    ap.add_argument("--arch", choices=["conv", "osc"], default="conv",
                    help="conv = B2/B3 temporal conv; osc = B4 oscillation+coupling")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = {"cache_dir": a.cache, "run_dir": a.run, "steps": a.steps, "batch_size": a.batch_size,
           "lr": a.lr, "lambda_style": a.lambda_style, "lambda_adv": a.lambda_adv, "seed": a.seed,
           "sim_w": a.sim_w, "var_w": 25.0, "cov_w": 1.0, "condition_content": not a.no_condition,
           "arch": a.arch, "target_fs": 200.0,
           "d": 128, "n_src": 8, "d_content": 128, "d_style": 64, "log_every": 50}
    out = train(cfg)
    print("done:", out)


if __name__ == "__main__":
    main()
