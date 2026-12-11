"""Démo interactive : choisir une classe, un échantillonneur, un nombre de pas et la guidance,
puis afficher les images générées, le temps de génération et le débruitage étape par étape.

Lancement (depuis la racine du dépôt) :  python demo/app.py
Sur Colab/Kaggle :                      python demo/app.py --share
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import gradio as gr
import numpy as np
import torch

from diffusion_fm.data import CLASS_NAMES
from diffusion_fm.utils import load_config, load_trained

cfg = load_config("configs/base.yaml")
model, diff = load_trained(cfg)
torch.set_num_threads(cfg["train"].get("num_threads", 2))
CHOICES = [CLASS_NAMES[c] for c in cfg["data"]["classes"]]
SAMPLERS = {"DDIM (déterministe)": "ddim", "DPM-Solver++ 2M (rapide)": "dpmpp2m", "DDPM (ancestral)": "ddpm"}


def to_img(x, scale=4):
    a = ((x.clamp(-1, 1) + 1) * 127.5).byte().squeeze(0).numpy()
    return np.kron(a, np.ones((scale, scale), dtype=np.uint8))


def tile(xs, scale=4):
    return np.concatenate([np.pad(to_img(x, scale), 2, constant_values=255) for x in xs], axis=1)


def generate(class_name, sampler_label, steps, w, n_images, seed):
    k = CHOICES.index(class_name)
    y = torch.full((int(n_images),), k, dtype=torch.long)
    t0 = time.perf_counter()
    x, traj = diff.sample(model, y, sampler=SAMPLERS[sampler_label], n_steps=int(steps), w=float(w),
                          seed=int(seed), return_traj=True)
    dt = time.perf_counter() - t0
    idx = np.unique(np.linspace(0, len(traj) - 1, 8).round().astype(int))
    steps_img = tile([traj[i][0] for i in idx], scale=3)
    nfe = int(steps) * (1 if float(w) in (0.0, 1.0) else 2)
    info = (f"**{dt:.2f} s** pour {int(n_images)} image(s) — {dt / int(n_images) * 1000:.0f} ms/image — "
            f"{nfe} évaluations du réseau")
    return tile(list(x)), steps_img, info


with gr.Blocks(title="Diffusion Fashion-MNIST") as demo:
    gr.Markdown("# Diffusion sur Fashion-MNIST\nChoisissez une classe et un nombre de pas : moins de pas = "
                "plus rapide, mais l'image peut se dégrader. Toutes les images sont **synthétiques**.")
    with gr.Row():
        with gr.Column(scale=1):
            c = gr.Dropdown(CHOICES, value=CHOICES[0], label="Classe")
            s = gr.Radio(list(SAMPLERS), value="DDIM (déterministe)", label="Échantillonneur")
            n = gr.Slider(2, 200, value=20, step=1, label="Nombre de pas")
            w = gr.Slider(0, 8, value=3, step=0.5, label="Guidance w (0 = ignore la classe)")
            k = gr.Slider(1, 8, value=4, step=1, label="Nombre d'images")
            sd = gr.Number(value=0, precision=0, label="Graine")
            b = gr.Button("Générer", variant="primary")
        with gr.Column(scale=2):
            out = gr.Image(label="Images générées", type="numpy")
            info = gr.Markdown()
            traj = gr.Image(label="Débruitage de la 1re image (du bruit vers l'image)", type="numpy")
    b.click(generate, [c, s, n, w, k, sd], [out, traj, info])
    demo.load(generate, [c, s, n, w, k, sd], [out, traj, info])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    demo.launch(share=a.share, server_port=a.port)
