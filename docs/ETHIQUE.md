# Réflexion éthique

**Données.** Fashion-MNIST est un jeu public sous licence MIT, composé de photos de produits issues du
catalogue de Zalando. Il ne contient ni personne ni donnée personnelle. Le risque lié aux données est donc faible.

**Mémorisation.** Un modèle génératif peut recopier ses exemples d'entraînement. Nous l'avons vérifié :
pour chaque image générée, nous cherchons l'image d'entraînement la plus proche et comparons cette distance
à celle obtenue pour de vraies images de test (`results/figures/08_*` et `09_*`). Ce contrôle est simple
(distance en pixels) et ne détecte pas toutes les formes de copie.

**Usage détourné.** Un modèle de 28 × 28 pixels n'a pas de potentiel de tromperie réaliste. En revanche, les
techniques étudiées (accélération, guidance) sont les mêmes que dans les grands générateurs d'images.
Ces modèles posent d'autres questions : hypertrucages, droits d'auteur des images d'entraînement, biais.
La démo indique clairement que les images sont **synthétiques**.

**Coût environnemental.** L'entraînement complet a pris environ 20 minutes de CPU. La réduction du nombre
de pas d'échantillonnage étudiée ici (de 1 000 à 10 – 20 pas) divise directement l'énergie de génération.

**Biais.** Les catégories de vêtements reflètent un catalogue commercial européen ; le modèle n'a aucune
notion d'autres styles vestimentaires. Sans conséquence ici, ce point devient important pour un modèle déployé.
