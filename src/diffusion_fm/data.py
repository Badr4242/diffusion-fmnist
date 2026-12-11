"""Chargement de Fashion-MNIST (format IDX d'origine) et création du sous-ensemble de travail."""
from __future__ import annotations

import gzip
import os
import urllib.request

import numpy as np
import torch
from torch.utils.data import TensorDataset

CLASS_NAMES = [
    "T-shirt/haut", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Basket", "Sac", "Bottine",
]

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
BASE_URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"


def download(raw_dir: str = "data/raw") -> None:
    """Télécharge les 4 fichiers IDX (≈30 Mo) s'ils sont absents."""
    os.makedirs(raw_dir, exist_ok=True)
    for fname in FILES.values():
        path = os.path.join(raw_dir, fname)
        if not os.path.exists(path):
            print(f"Téléchargement de {fname} ...")
            urllib.request.urlretrieve(BASE_URL + fname, path)


def _read_idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_split(split: str, raw_dir: str = "data/raw"):
    """Renvoie (images uint8 [N,28,28], labels int64 [N])."""
    x = _read_idx(os.path.join(raw_dir, FILES[f"{split}_images"]))
    y = _read_idx(os.path.join(raw_dir, FILES[f"{split}_labels"])).astype(np.int64)
    return x, y


def make_subset(x, y, classes, per_class=None, seed=0):
    """Garde les classes demandées, ré-indexe les labels 0..K-1, limite à per_class images par classe."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in classes:
        ic = np.where(y == c)[0]
        if per_class is not None:
            ic = rng.choice(ic, size=min(per_class, len(ic)), replace=False)
        idx.append(ic)
    idx = np.concatenate(idx)
    rng.shuffle(idx)
    remap = {c: i for i, c in enumerate(classes)}
    y_new = np.array([remap[int(v)] for v in y[idx]], dtype=np.int64)
    return x[idx], y_new


def to_tensor(x: np.ndarray) -> torch.Tensor:
    """uint8 [N,28,28] -> float [N,1,28,28] dans [-1, 1]."""
    return torch.from_numpy(x).float().div(127.5).sub(1.0).unsqueeze(1)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """float [-1,1] [N,1,H,W] -> uint8 [N,H,W]."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().squeeze(1).cpu().numpy()


def get_dataset(cfg: dict, split: str = "train") -> TensorDataset:
    d = cfg["data"]
    x, y = load_split(split, d.get("raw_dir", "data/raw"))
    per_class = d.get("per_class_train") if split == "train" else None
    x, y = make_subset(x, y, d["classes"], per_class, seed=cfg.get("seed", 0))
    return TensorDataset(to_tensor(x), torch.from_numpy(y))
