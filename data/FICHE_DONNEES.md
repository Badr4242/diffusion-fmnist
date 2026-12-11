# Fiche des données — Fashion-MNIST

| Élément | Valeur |
|---|---|
| Source | Zalando Research — https://github.com/zalandoresearch/fashion-mnist |
| Licence | MIT (Copyright © 2017 Zalando SE) |
| Contenu | 70 000 images d'articles de mode, 28 × 28, niveaux de gris, 10 classes |
| Découpage officiel | 60 000 entraînement / 10 000 test |
| Taille | ≈ 30 Mo (4 fichiers `.gz` au format IDX) |
| Téléchargement | `python data/download.py` → `data/raw/` (dossier ignoré par Git) |

## Sous-ensemble utilisé (conforme au guide : « 10 000 à 20 000 images et 3 à 5 classes »)

| Indice d'origine | Classe | Indice dans le projet |
|---|---|---|
| 0 | T-shirt/haut | 0 |
| 1 | Pantalon | 1 |
| 7 | Basket | 2 |
| 8 | Sac | 3 |
| 9 | Bottine | 4 |

* **Entraînement du modèle de diffusion** : 4 000 images tirées au hasard par classe (graine 0) → **20 000 images**.
* **Classifieur d'évaluation** : les 30 000 images d'entraînement des 5 classes.
* **Test** : les 5 000 images de test officielles des 5 classes ; jamais utilisées pour entraîner.
* **Prétraitement** : valeurs ramenées dans [-1, 1], aucune augmentation.

## Pourquoi ces classes ?
Elles ont des formes bien distinctes (haut, bas, chaussure basse, sac, chaussure haute), ce qui rend la
précision de classe interprétable. Les classes très proches entre elles (Pull / Manteau / Chemise) sont
écartées pour la première version ; elles constituent une extension naturelle.
