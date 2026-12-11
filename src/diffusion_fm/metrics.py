"""Mesures d'évaluation.

Les métriques classiques (FID avec Inception-v3) sont mal adaptées à des images 28×28 en niveaux de gris.
On entraîne donc un petit classifieur CNN sur les vraies images et on utilise :
  * FID-FM   : distance de Fréchet entre les caractéristiques (couche avant-dernière, 128-d) des vraies
               images de test et des images générées (plus bas = meilleur) ;
  * Précision de classe : part des images générées que le classifieur range dans la classe demandée ;
  * Diversité : distance moyenne entre paires d'images d'une même classe dans l'espace des caractéristiques,
               rapportée à celle des vraies images (1,0 = aussi divers que les données) ;
  * Mémorisation : distance au plus proche voisin dans le jeu d'entraînement (pixels).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg


class FeatureNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU())
        self.head = nn.Linear(128, num_classes)

    def features(self, x):
        return self.fc(self.conv(x))

    def forward(self, x):
        return self.head(self.features(x))


def train_classifier(x_train, y_train, x_test, y_test, epochs=4, bs=128, seed=0):
    torch.manual_seed(seed)
    net = FeatureNet(int(y_train.max()) + 1)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    n = x_train.shape[0]
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(net(x_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = accuracy(net, x_test, y_test)
        print(f"classifieur époque {ep + 1}: précision test = {acc:.4f}")
    return net.eval()


@torch.no_grad()
def _batched(fn, x, bs=1000):
    return torch.cat([fn(x[i:i + bs]) for i in range(0, x.shape[0], bs)])


@torch.no_grad()
def accuracy(net, x, y):
    net.eval()
    pred = _batched(net, x).argmax(1)
    return (pred == y).float().mean().item()


@torch.no_grad()
def features(net, x):
    net.eval()
    return _batched(net.features, x).numpy().astype(np.float64)


def frechet(f1: np.ndarray, f2: np.ndarray) -> float:
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    # petite régularisation : certaines dimensions (ReLU inactives) ont une variance nulle
    off = np.eye(s1.shape[0]) * 1e-6
    s1, s2 = s1 + off, s2 + off
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):  # compatibilité anciennes versions de SciPy
        covmean = covmean[0]
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def diversity(feats: np.ndarray, labels: np.ndarray) -> float:
    """Distance euclidienne moyenne entre paires d'une même classe (moyennée sur les classes)."""
    out = []
    for c in np.unique(labels):
        f = torch.from_numpy(feats[labels == c])
        d = torch.cdist(f, f)
        n = f.shape[0]
        out.append((d.sum() / (n * (n - 1))).item())
    return float(np.mean(out))


@torch.no_grad()
def nearest_neighbor_dist(x: torch.Tensor, ref: torch.Tensor, bs=250) -> np.ndarray:
    """Distance L2 (pixels dans [-1,1]) de chaque image de x à son plus proche voisin dans ref."""
    a = x.flatten(1)
    b = ref.flatten(1)
    return torch.cat([torch.cdist(a[i:i + bs], b).min(1).values for i in range(0, a.shape[0], bs)]).numpy()
