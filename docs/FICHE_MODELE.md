# Fiche du modèle — U-Net de diffusion conditionnel (Fashion-MNIST)

## Description
* **Type** : modèle de diffusion débruitant (DDPM, Ho et al. 2020) qui prédit le bruit ε ajouté à l'image.
* **Architecture** : U-Net compact, 3 niveaux (28 → 14 → 7 px), canaux 16/32/64, blocs résiduels
  modulés (FiLM) par le pas de temps et la classe, une couche d'auto-attention à 7 × 7.
  **548 273 paramètres** (≈ 2,2 Mo en float32).
* **Conditionnement** : 5 classes + une classe « vide » (10 % des exemples à l'entraînement), ce qui permet
  la **guidance sans classifieur** (Ho & Salimans 2022).
* **Bruit** : 1 000 pas, calendrier cosinus (Nichol & Dhariwal 2021).
* **Échantillonneurs** : DDPM ancestral, DDIM (Song et al. 2021), DPM-Solver++ 2M (Lu et al. 2022).

## Entraînement
* 20 000 images, 20 époques, lots de 128, AdamW, taux d'apprentissage max 4e-4 (OneCycle), EMA 0,999.
* Matériel : CPU 2 cœurs (aucun GPU) — ≈ 20 minutes. Sur un GPU T4 de Colab : environ 1 à 2 minutes.
* Mémoire GPU estimée : < 1 Go, bien en dessous de la limite de 12 Go demandée.

## Usage prévu
Pédagogique : comprendre la diffusion et mesurer le compromis vitesse / qualité / diversité.

## Hors périmètre
Génération d'images réalistes ou haute résolution, usage commercial, toute image de personne.

## Limites connues
* Images 28 × 28 en niveaux de gris seulement, 5 classes.
* Les mesures (FID-FM) reposent sur un classifieur maison, non comparables aux FID publiés.
* 500 images par configuration : le FID-FM a une variance non négligeable (voir rapport).

## Résultats
Voir `results/tables/` et le rapport (`report/`).
