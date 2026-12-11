"""Génère toutes les figures de results/figures à partir des tableaux et échantillons en cache.

Usage : python -m diffusion_fm.figures --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data import CLASS_NAMES, load_split, make_subset, to_tensor
from .utils import load_config, load_trained

FIG = "results/figures"
COLORS = {"ddpm": "#2a6fdb", "ddim": "#e07b39", "dpmpp2m": "#2e9e6a"}
LABELS = {"ddpm": "DDPM (ancestral)", "ddim": "DDIM (η=0)", "dpmpp2m": "DPM-Solver++ 2M"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 150, "savefig.bbox": "tight"})


def grid(x: np.ndarray, nrow: int, pad: int = 1) -> np.ndarray:
    n = x.shape[0]
    ncol = int(np.ceil(n / nrow))
    out = np.ones((nrow * (28 + pad) + pad, ncol * (28 + pad) + pad))
    for i in range(n):
        r, c = divmod(i, ncol)
        out[pad + r * (28 + pad): pad + r * (28 + pad) + 28, pad + c * (28 + pad): pad + c * (28 + pad) + 28] = x[i]
    return out


def to01(x):
    return (np.asarray(x, dtype=np.float32).reshape(-1, 28, 28) + 1) / 2


def load_samples(key):
    z = np.load(f"results/samples/{key}.npz")
    return z["x"].astype(np.float32), z["y"]


def pick(x, y, per_class=8):
    return np.concatenate([x[y == c][:per_class] for c in np.unique(y)])


def fig_loss():
    df = pd.read_csv("results/tables/train_log.csv")
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(df.epoch, df.loss, marker="o", color="#2a6fdb")
    ax.set_xlabel("Époque"); ax.set_ylabel("Perte MSE (bruit)")
    ax.set_title("Courbe d'apprentissage")
    ax.set_yscale("log")
    fig.savefig(f"{FIG}/01_courbe_perte.png"); plt.close(fig)


def fig_real_vs_baseline_vs_model(cfg):
    classes = cfg["data"]["classes"]
    x, y = make_subset(*load_split("test"), classes, None, seed=3)
    real = pick(to_tensor(x).numpy(), y)
    xb, yb = load_samples("baseline_pca")
    xd, yd = load_samples("ddim_50_w3.0")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, im, t in zip(axes, [real, pick(xb, yb), pick(xd, yd)],
                         ["Vraies images (test)", "Baseline ACP-gaussienne", "Diffusion — DDIM 50 pas, w=3"]):
        ax.imshow(grid(to01(im), len(classes)), cmap="gray", vmin=0, vmax=1)
        ax.set_title(t); ax.axis("off")
    fig.text(0.5, 0.02, "Lignes : " + ", ".join(CLASS_NAMES[c] for c in classes), ha="center", fontsize=9)
    fig.savefig(f"{FIG}/02_reel_baseline_diffusion.png"); plt.close(fig)


def fig_tradeoff():
    df = pd.read_csv("results/tables/eval_samplers.csv")
    ref = df[df.method.str.startswith("Vraies")].iloc[0]
    base = df[df.method.str.startswith("Baseline")].iloc[0]
    d = df[df.method == "Diffusion"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for s, g in d.groupby("sampler"):
        g = g.sort_values("steps")
        axes[0].plot(g.steps, g.fid_fm, marker="o", color=COLORS[s], label=LABELS[s])
        axes[1].plot(g.steps, g.class_acc * 100, marker="o", color=COLORS[s], label=LABELS[s])
        axes[2].plot(g.steps, g.sec_per_img * 1000, marker="o", color=COLORS[s], label=LABELS[s])
    axes[0].axhline(ref.fid_fm, ls="--", c="gray", lw=1); axes[0].text(1000, ref.fid_fm, " vraies images", va="bottom", ha="right", fontsize=8, color="gray")
    axes[0].axhline(base.fid_fm, ls=":", c="#b33", lw=1); axes[0].text(1000, base.fid_fm, " baseline ACP", va="bottom", ha="right", fontsize=8, color="#b33")
    axes[0].set_ylabel("FID-FM (↓)"); axes[0].set_yscale("log")
    axes[1].set_ylabel("Précision de classe % (↑)")
    axes[2].set_ylabel("ms par image (CPU, lot de 500)"); axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("Nombre de pas d'échantillonnage")
    axes[0].legend(fontsize=8)
    fig.suptitle("Compromis vitesse / qualité selon l'échantillonneur (guidance w = 3)")
    fig.savefig(f"{FIG}/03_compromis_pas.png"); plt.close(fig)


def fig_sampler_grid():
    rows = [("ddpm", [10, 20, 50, 1000]), ("ddim", [5, 10, 20, 50]), ("dpmpp2m", [5, 10, 20, 50])]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9.5))
    for r, (s, steps) in enumerate(rows):
        for c, n in enumerate(steps):
            x, y = load_samples(f"{s}_{n}_w3.0")
            axes[r, c].imshow(grid(to01(pick(x, y, 6)), 5), cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_title(f"{LABELS[s]} — {n} pas", fontsize=9); axes[r, c].axis("off")
    fig.suptitle("Mêmes graines de bruit, différents échantillonneurs et nombres de pas")
    fig.savefig(f"{FIG}/04_grilles_echantillonneurs.png"); plt.close(fig)


def fig_guidance():
    df = pd.read_csv("results/tables/eval_guidance.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    axes[0].plot(df.w, df.fid_fm, marker="o", c="#2a6fdb"); axes[0].set_ylabel("FID-FM (↓)")
    axes[1].plot(df.w, df.class_acc * 100, marker="o", c="#e07b39"); axes[1].set_ylabel("Précision de classe % (↑)")
    axes[2].plot(df.w, df.diversity, marker="o", c="#2e9e6a"); axes[2].axhline(1, ls="--", c="gray", lw=1)
    axes[2].set_ylabel("Diversité relative (1 = données)")
    for ax in axes:
        ax.set_xlabel("Intensité de guidance w")
    fig.suptitle("Effet de la guidance sans classifieur (DDIM, 50 pas)")
    fig.savefig(f"{FIG}/05_guidance_courbes.png"); plt.close(fig)

    ws = [0.0, 1.0, 3.0, 7.0]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, w in zip(axes, ws):
        x, y = load_samples(f"ddim_50_w{w}")
        ax.imshow(grid(to01(pick(x, y, 6)), 5), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"w = {w:g}" + (" (inconditionnel)" if w == 0 else "")); ax.axis("off")
    fig.savefig(f"{FIG}/06_guidance_exemples.png"); plt.close(fig)


def fig_trajectory(cfg):
    model, diff = load_trained(cfg)
    K = len(cfg["data"]["classes"])
    y = torch.arange(K)
    _, traj = diff.sample(model, y, sampler="ddim", n_steps=50, w=3.0, seed=7, return_traj=True)
    keep = [0, 10, 20, 30, 40, 45, 48, 50]
    fig, axes = plt.subplots(K, len(keep), figsize=(len(keep) * 1.3, K * 1.35))
    for j, k in enumerate(keep):
        for i in range(K):
            axes[i, j].imshow(to01(traj[k][i].numpy())[0], cmap="gray", vmin=0, vmax=1)
            axes[i, j].axis("off")
        axes[0, j].set_title(f"pas {k}", fontsize=9)
    fig.suptitle("Débruitage progressif (DDIM, 50 pas) : du bruit pur à l'image")
    fig.savefig(f"{FIG}/07_trajectoire_debruitage.png"); plt.close(fig)


def fig_memorisation(cfg):
    nn_gen = np.load("results/samples/nn_gen.npy")
    nn_test = np.load("results/samples/nn_test.npy")
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.hist(nn_test, bins=40, alpha=0.6, label="Images de test réelles", color="gray", density=True)
    ax.hist(nn_gen, bins=40, alpha=0.6, label="Images générées", color="#2a6fdb", density=True)
    ax.set_xlabel("Distance L2 au plus proche voisin d'entraînement"); ax.set_ylabel("Densité")
    ax.legend(); ax.set_title("Le modèle recopie-t-il ses données ?")
    fig.savefig(f"{FIG}/08_memorisation_histogramme.png"); plt.close(fig)

    xs, _ = make_subset(*load_split("train"), cfg["data"]["classes"], cfg["data"]["per_class_train"], seed=cfg["seed"])
    xt = to_tensor(xs)
    xg, _ = load_samples("ddim_50_w3.0")
    order = np.argsort(nn_gen)[:8]
    g = torch.from_numpy(xg[order])
    nn_idx = torch.cdist(g.flatten(1), xt.flatten(1)).argmin(1)
    fig, axes = plt.subplots(2, 8, figsize=(10, 2.8))
    for j in range(8):
        axes[0, j].imshow(to01(g[j].numpy())[0], cmap="gray"); axes[0, j].axis("off")
        axes[1, j].imshow(to01(xt[nn_idx[j]].numpy())[0], cmap="gray"); axes[1, j].axis("off")
        axes[0, j].set_title(f"d={nn_gen[order[j]]:.1f}", fontsize=8)
    axes[0, 0].text(-8, 14, "généré", rotation=90, va="center", fontsize=9)
    axes[1, 0].text(-8, 14, "plus proche\nentraînement", rotation=90, va="center", fontsize=8)
    fig.suptitle("Les 8 images générées les plus proches du jeu d'entraînement", fontsize=10)
    fig.savefig(f"{FIG}/09_memorisation_paires.png"); plt.close(fig)


def main(cfg_path):
    cfg = load_config(cfg_path)
    os.makedirs(FIG, exist_ok=True)
    fig_loss()
    fig_real_vs_baseline_vs_model(cfg)
    fig_tradeoff()
    fig_sampler_grid()
    fig_guidance()
    fig_trajectory(cfg)
    fig_memorisation(cfg)
    print("Figures écrites dans", FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    main(ap.parse_args().config)
