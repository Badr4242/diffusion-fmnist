"""Entraînement du U-Net de diffusion.  Usage : python -m diffusion_fm.train --config configs/base.yaml"""
from __future__ import annotations

import argparse
import csv
import os
import time

import torch
from torch.utils.data import DataLoader

from .data import get_dataset
from .model import count_params
from .utils import EMA, build, load_config, seed_all


def main(cfg_path: str, epochs: int | None = None):
    cfg = load_config(cfg_path)
    tc = cfg["train"]
    seed_all(cfg["seed"])
    torch.set_num_threads(tc.get("num_threads", 2))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = get_dataset(cfg, "train")
    dl = DataLoader(ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True)
    model, diff = build(cfg)
    model.to(device)
    diff.alpha_bar = diff.alpha_bar.to(device) if device == "cuda" else diff.alpha_bar
    ema = EMA(model, tc["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=0.0)
    n_ep = epochs or tc["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=n_ep * len(dl), pct_start=0.05)
    print(f"{len(ds)} images, {count_params(model):,} paramètres, {n_ep} époques, appareil={device}")

    os.makedirs(os.path.dirname(tc["out"]), exist_ok=True)
    log_path = os.path.join("results", "tables", "train_log.csv")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "seconds"])

    t_start = time.time()
    for ep in range(1, n_ep + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            loss = diff.loss(model, x.to(device), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            tot += loss.item() * x.shape[0]
            n += x.shape[0]
        el = time.time() - t_start
        print(f"époque {ep:02d}  perte={tot / n:.4f}  temps={el / 60:.1f} min", flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, round(tot / n, 5), round(el, 1)])
        torch.save({"model": model.state_dict(), "ema": ema.shadow.state_dict(), "epoch": ep, "config": cfg},
                   tc["out"])
    print("Terminé :", tc["out"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    main(a.config, a.epochs)
