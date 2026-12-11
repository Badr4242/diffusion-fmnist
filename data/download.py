"""Télécharge Fashion-MNIST (≈30 Mo, 4 fichiers IDX) dans data/raw/.  Usage : python data/download.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from diffusion_fm.data import download  # noqa: E402

if __name__ == "__main__":
    download(os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw"))
    print("OK")
