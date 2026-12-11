"""Baseline générative simple (sans réseau de neurones) : une gaussienne dans l'espace ACP de chaque classe.

Elle sert de point de comparaison bas : rapide, mais produit des images floues et peu réalistes.
"""
from __future__ import annotations

import numpy as np
import torch


class PCABaseline:
    def __init__(self, n_components: int = 40):
        self.k = n_components
        self.params = {}

    def fit(self, x: torch.Tensor, y: torch.Tensor):
        X = x.flatten(1).numpy().astype(np.float64)
        for c in np.unique(y.numpy()):
            Xc = X[y.numpy() == c]
            mu = Xc.mean(0)
            U, S, Vt = np.linalg.svd(Xc - mu, full_matrices=False)
            std = S[: self.k] / np.sqrt(len(Xc) - 1)
            self.params[int(c)] = (mu, Vt[: self.k], std)
        return self

    def sample(self, labels: torch.Tensor, seed: int = 0) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        out = np.zeros((len(labels), 784))
        for i, c in enumerate(labels.tolist()):
            mu, V, std = self.params[c]
            out[i] = mu + (rng.standard_normal(self.k) * std) @ V
        return torch.from_numpy(out).float().clamp(-1, 1).view(-1, 1, 28, 28)
