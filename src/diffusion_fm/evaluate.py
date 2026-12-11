"""Évaluation complète : baseline, échantillonneurs × nombre de pas, guidance, mémorisation.

Usage : python -m diffusion_fm.evaluate --config configs/base.yaml
Les échantillons générés sont mis en cache dans results/samples/*.npz (ignorés par Git).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .baseline import PCABaseline
from .data import load_split, make_subset, to_tensor
from .diffusion import nfe
from .metrics import (accuracy, diversity, features, frechet, nearest_neighbor_dist,
                      train_classifier)
from .utils import load_config, load_trained, seed_all

SAMPLER_GRID = {
    "ddpm": [10, 20, 50, 100, 1000],
    "ddim": [5, 10, 20, 50, 100],
    "dpmpp2m": [5, 10, 20, 50],
}
GUIDANCE_GRID = [0.0, 1.0, 2.0, 3.0, 5.0, 7.0]
MAIN_W = 3.0


def get_classifier(cfg, path="checkpoints/classifier.pt"):
    classes = cfg["data"]["classes"]
    x, y = make_subset(*load_split("train"), classes, None, seed=1)
    xt, yt = make_subset(*load_split("test"), classes, None, seed=1)
    x, y, xt, yt = to_tensor(x), torch.from_numpy(y), to_tensor(xt), torch.from_numpy(yt)
    if os.path.exists(path):
        from .metrics import FeatureNet
        net = FeatureNet(len(classes))
        net.load_state_dict(torch.load(path))
        net.eval()
    else:
        net = train_classifier(x, y, xt, yt)
        torch.save(net.state_dict(), path)
    return net, (x, y), (xt, yt)


def score(net, real_feats, gen, labels, real_div):
    f = features(net, gen)
    return {
        "fid_fm": round(frechet(real_feats, f), 2),
        "class_acc": round(accuracy(net, gen, labels), 4),
        "diversity": round(diversity(f, labels.numpy()) / real_div, 3),
    }


def main(cfg_path):
    cfg = load_config(cfg_path)
    torch.set_num_threads(cfg["train"].get("num_threads", 2))
    seed_all(cfg["seed"])
    os.makedirs("results/samples", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    K = len(cfg["data"]["classes"])
    n_pc = cfg["eval"]["n_per_class"]
    labels = torch.arange(K).repeat_interleave(n_pc)

    net, (x_tr_all, y_tr_all), (x_te, y_te) = get_classifier(cfg)
    clf_acc = accuracy(net, x_te, y_te)
    real_feats = features(net, x_te)
    real_div = diversity(real_feats, y_te.numpy())

    # jeu d'entraînement réellement vu par le modèle de diffusion (pour la mémorisation)
    xs, ys = make_subset(*load_split("train"), cfg["data"]["classes"], cfg["data"]["per_class_train"], seed=cfg["seed"])
    x_train_seen = to_tensor(xs)

    rows = []
    # 1) Référence : vraies images d'entraînement (même effectif) -> plancher du FID-FM pour N=500
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(y_tr_all.numpy() == c)[0], n_pc, replace=False) for c in range(K)])
    ref = score(net, real_feats, x_tr_all[idx], y_tr_all[idx], real_div)
    rows.append({"method": "Vraies images (référence)", "sampler": "-", "steps": 0, "w": None, "nfe": 0,
                 "sec_per_img": 0.0, **ref})

    # 2) Baseline non-diffusion : gaussienne ACP par classe
    t0 = time.perf_counter()
    base = PCABaseline(n_components=40).fit(x_train_seen, torch.from_numpy(ys))
    xb = base.sample(labels, seed=0)
    tb = (time.perf_counter() - t0) / len(labels)
    rows.append({"method": "Baseline ACP-gaussienne", "sampler": "-", "steps": 0, "w": None, "nfe": 0,
                 "sec_per_img": round(tb, 6), **score(net, real_feats, xb, labels, real_div)})
    np.savez_compressed("results/samples/baseline_pca.npz", x=xb.numpy().astype(np.float16), y=labels.numpy())

    model, diff = load_trained(cfg)

    def run(sampler, steps, w):
        key = f"{sampler}_{steps}_w{w}"
        cache = f"results/samples/{key}.npz"
        if os.path.exists(cache):
            z = np.load(cache)
            return torch.from_numpy(z["x"].astype(np.float32)), float(z["sec"])
        x, sec = diff.timed_sample(model, labels, sampler=sampler, n_steps=steps, w=w, seed=cfg["eval"]["seed"])
        np.savez_compressed(cache, x=x.numpy().astype(np.float16), y=labels.numpy(), sec=sec)
        print(f"{key}: {sec:.1f} s", flush=True)
        return x, sec

    # 3) Échantillonneurs × nombre de pas (guidance w=3)
    for sampler, grid in SAMPLER_GRID.items():
        for steps in grid:
            x, sec = run(sampler, steps, MAIN_W)
            rows.append({"method": "Diffusion", "sampler": sampler, "steps": steps, "w": MAIN_W,
                         "nfe": nfe(sampler, steps, MAIN_W), "sec_per_img": round(sec / len(labels), 5),
                         **score(net, real_feats, x, labels, real_div)})
            pd.DataFrame(rows).to_csv("results/tables/eval_samplers.csv", index=False)

    # 4) Intensité de la guidance (DDIM, 50 pas)
    g_rows = []
    for w in GUIDANCE_GRID:
        x, sec = run("ddim", 50, w)
        g_rows.append({"w": w, "nfe": nfe("ddim", 50, w), "sec_per_img": round(sec / len(labels), 5),
                       **score(net, real_feats, x, labels, real_div)})
        pd.DataFrame(g_rows).to_csv("results/tables/eval_guidance.csv", index=False)

    # 5) Mémorisation : plus proche voisin dans le jeu d'entraînement
    x_main, _ = run("ddim", 50, MAIN_W)
    nn_gen = nearest_neighbor_dist(x_main, x_train_seen)
    nn_test = nearest_neighbor_dist(x_te[:500], x_train_seen)
    mem = {
        "nn_dist_generated_median": float(np.median(nn_gen)),
        "nn_dist_test_median": float(np.median(nn_test)),
        "frac_generated_closer_than_1pct_test": float((nn_gen < np.percentile(nn_test, 1)).mean()),
        "classifier_test_accuracy": clf_acc,
        "n_generated_per_config": int(len(labels)),
    }
    np.save("results/samples/nn_gen.npy", nn_gen)
    np.save("results/samples/nn_test.npy", nn_test)
    with open("results/tables/memorisation.json", "w") as f:
        json.dump(mem, f, indent=2)
    print(json.dumps(mem, indent=2))
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(g_rows).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    main(ap.parse_args().config)
