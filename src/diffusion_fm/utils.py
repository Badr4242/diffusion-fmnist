"""Fonctions utilitaires : configuration, construction du modèle, chargement de checkpoint."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
import yaml

from .diffusion import Diffusion
from .model import UNet


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build(cfg: dict):
    m = cfg["model"]
    model = UNet(base=m["base"], mults=tuple(m["mults"]), num_classes=len(cfg["data"]["classes"]),
                 emb_dim=m["emb_dim"])
    d = cfg["diffusion"]
    diff = Diffusion(T=d["T"], schedule=d["schedule"], p_uncond=d["p_uncond"])
    return model, diff


def load_trained(cfg: dict, path: str | None = None, ema: bool = True):
    model, diff = build(cfg)
    ckpt = torch.load(path or cfg["train"]["out"], map_location="cpu")
    model.load_state_dict(ckpt["ema" if ema else "model"])
    model.eval()
    return model, diff


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
