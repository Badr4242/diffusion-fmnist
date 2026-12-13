# Projet 4 — Comprendre et accélérer la diffusion

Un petit modèle de diffusion (**U-Net de 0,55 M paramètres**) entraîné sur **5 classes de Fashion-MNIST**.
On compare ensuite plusieurs façons de retirer le bruit (DDPM, DDIM, DPM-Solver++) pour générer
**aussi bien en 10 pas qu'en 1 000**.

![Débruitage](demo/debruitage.gif)

## Résultat principal

| Méthode | Pas | ms / image* | FID-FM ↓ | Précision de classe ↑ | Diversité (1 = données) |
|---|---:|---:|---:|---:|---:|
| Vraies images (référence) | – | – | 7,2 | 99,0 % | 0,98 |
| Baseline ACP-gaussienne | – | 7 | 178,1 | 93,6 % | 0,72 |
| DDPM (référence lente) | 1 000 | 1 595 | 28,4 | 99,8 % | 0,74 |
| DDPM | 50 | 97 | 32,3 | 99,6 % | 0,70 |
| DDIM | 50 | 80 | 26,5 | 99,0 % | 0,80 |
| DDIM | 10 | 17 | 43,2 | 98,8 % | 0,77 |
| **DPM-Solver++ 2M** | **10** | **17** | **24,6** | **99,2 %** | **0,85** |
| DPM-Solver++ 2M | 5 | 8 | 61,9 | 96,0 % | 0,90 |

\* CPU 2 cœurs, lot de 500 images, guidance w = 3. Sur 3 graines, DPM-Solver++ 10 pas donne un FID-FM de 22,5 ± 0,7.

**À retenir :** avec DPM-Solver++, **10 pas suffisent** pour égaler ou dépasser la qualité de DDPM à
1 000 pas. La génération est **≈ 95 × plus rapide**. En dessous de 10 pas, la qualité chute nettement. La guidance
sans classifieur est indispensable avec ce petit modèle. **w ≈ 3** donne le meilleur FID-FM ; au-delà, la
qualité et la diversité baissent. Aucun signe de recopie des images d'entraînement n'a été détecté.

## Installation

```bash
git clone https://github.com/Badr4242/diffusion-fmnist.git
cd diffusion-fmnist
pip install -r requirements.txt
python data/download.py            # ≈ 30 Mo dans data/raw/
```

Sur Colab ou Kaggle, chaque notebook contient une première cellule qui clone le dépôt et installe tout.

## Lancement

```bash
export PYTHONPATH=src
python -m diffusion_fm.train    --config configs/base.yaml   # ≈ 20 min CPU, 1-2 min GPU T4
python -m diffusion_fm.evaluate --config configs/base.yaml   # ≈ 35 min CPU (dont 13 min pour DDPM 1000 pas)
python -m diffusion_fm.figures  --config configs/base.yaml
python scripts/extra_experiments.py                          # variance par graine, latence, GIF
python demo/app.py                                           # démo interactive (ajouter --share sur Colab)
```

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | `01_donnees`, `02_baseline`, `03_modele`, `04_evaluation`, `05_demo` (exécutés, avec sorties) |
| `src/diffusion_fm/` | `data.py`, `model.py` (U-Net), `diffusion.py` (bruitage + 3 échantillonneurs + guidance), `train.py`, `baseline.py`, `metrics.py`, `evaluate.py`, `figures.py` |
| `configs/` | `base.yaml` : tous les paramètres de l'expérience |
| `data/` | `download.py` et `FICHE_DONNEES.md` (les données elles-mêmes ne sont pas versionnées) |
| `results/` | `figures/` (9 figures), `tables/` (CSV et JSON de toutes les mesures, journaux) |
| `demo/` | `app.py` (Gradio), `debruitage.gif`, `capture_demo.png` |
| `report/` | Rapport final (`.docx` et `.pdf`) |
| `docs/` | `LICENCES.md`, `FICHE_MODELE.md`, `ETHIQUE.md` |

Les checkpoints (`checkpoints/`) et les échantillons bruts (`results/samples/`) sont ignorés par Git.

## Mesures utilisées

* **FID-FM** : distance de Fréchet calculée sur les caractéristiques d'un petit CNN entraîné sur Fashion-MNIST
  (précision test : 98,3 %). On n'utilise pas Inception-v3, inadapté à des images 28 × 28 en niveaux de gris.
  Ces valeurs ne sont donc **pas comparables** aux FID publiés.
* **Précision de classe** : part des images que le CNN classe dans la classe demandée.
* **Diversité relative** : distance moyenne entre images d'une même classe, divisée par celle des vraies images.
* **Vitesse** : ms par image et nombre d'évaluations du réseau (NFE).
* **Mémorisation** : distance de chaque image générée à son plus proche voisin d'entraînement.

## Répartition du travail

Projet réalisé par **Badr Boulaid** et **Ilyass Kabbouri**. Toutes les étapes ont été menées en commun.

| Tâche | Réalisé par |
|---|---|
| Données et baseline ACP (notebooks 01–02) | Badr Boulaid et Ilyass Kabbouri |
| Modèle U-Net et entraînement (notebook 03) | Badr Boulaid et Ilyass Kabbouri |
| Échantillonneurs, guidance et évaluation (notebook 04) | Badr Boulaid et Ilyass Kabbouri |
| Démo interactive et vidéo (notebook 05) | Badr Boulaid et Ilyass Kabbouri |
| Rapport, documentation et soutenance | Badr Boulaid et Ilyass Kabbouri |<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/a25ddd70-5f1e-492c-8723-307127aef936" />

## Références

* Ho, Jain, Abbeel (2020). *Denoising Diffusion Probabilistic Models*.
* Song, Meng, Ermon (2021). *Denoising Diffusion Implicit Models*.
* Nichol, Dhariwal (2021). *Improved Denoising Diffusion Probabilistic Models* (calendrier cosinus).
* Ho, Salimans (2022). *Classifier-Free Diffusion Guidance*.
* Lu et al. (2022). *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models*.
* Xiao, Rasul, Vollgraf (2017). *Fashion-MNIST* — licence MIT.
