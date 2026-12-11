"""Construit les 5 notebooks numérotés de notebooks/ (à exécuter ensuite avec nbconvert)."""
import nbformat as nbf

SETUP = '''# Préparation (fonctionne en local, sur Colab et sur Kaggle)
import os, sys
if "google.colab" in sys.modules or os.path.exists("/kaggle"):
    if not os.path.exists("diffusion-fmnist"):
        !git clone https://github.com/<votre-compte>/diffusion-fmnist.git
    %cd diffusion-fmnist
    !pip install -q -r requirements.txt
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, "src")
import torch, numpy as np, matplotlib.pyplot as plt
torch.set_num_threads(2)
%matplotlib inline'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return n


notebooks = {
"01_donnees.ipynb": [
("md", "# 01 — Données : Fashion-MNIST\nTéléchargement, sous-ensemble de 5 classes (20 000 images d'entraînement) et premières observations."),
("code", SETUP),
("code", '''from diffusion_fm.data import download, load_split, make_subset, CLASS_NAMES
from diffusion_fm.utils import load_config
download("data/raw")
cfg = load_config("configs/base.yaml")
x_tr, y_tr = load_split("train"); x_te, y_te = load_split("test")
print("Jeu complet :", x_tr.shape, x_te.shape, "valeurs", x_tr.min(), "→", x_tr.max())'''),
("code", '''classes = cfg["data"]["classes"]
xs, ys = make_subset(x_tr, y_tr, classes, cfg["data"]["per_class_train"], seed=cfg["seed"])
print("Sous-ensemble d'entraînement :", xs.shape)
for k, c in enumerate(classes):
    print(f"  {k} = {CLASS_NAMES[c]:<14} {np.sum(ys == k)} images")'''),
("code", '''fig, axes = plt.subplots(len(classes), 10, figsize=(10, 5.5))
for k, c in enumerate(classes):
    for j, i in enumerate(np.where(ys == k)[0][:10]):
        axes[k, j].imshow(xs[i], cmap="gray"); axes[k, j].axis("off")
    axes[k, 0].set_title(CLASS_NAMES[c], fontsize=8, loc="left")
plt.suptitle("Exemples des 5 classes retenues"); plt.show()'''),
("code", '''# Image moyenne par classe et intensité moyenne : les classes sont bien séparées
fig, axes = plt.subplots(1, len(classes), figsize=(10, 2.2))
for k, c in enumerate(classes):
    axes[k].imshow(xs[ys == k].mean(0), cmap="magma"); axes[k].axis("off")
    axes[k].set_title(f"{CLASS_NAMES[c]}\\nμ={xs[ys == k].mean():.0f}", fontsize=8)
plt.show()'''),
("md", "**À retenir** : images 28 × 28 en niveaux de gris, 5 classes équilibrées (4 000 chacune). On normalise dans [-1, 1], l'échelle sur laquelle travaille le processus de bruitage."),
],
"02_baseline.ipynb": [
("md", "# 02 — Baseline : gaussienne dans l'espace ACP\nAvant tout réseau, une baseline simple : pour chaque classe, on garde les 40 premières composantes principales et on tire des coefficients gaussiens. Elle fixe un niveau « plancher » de qualité."),
("code", SETUP),
("code", '''from diffusion_fm.data import load_split, make_subset, to_tensor
from diffusion_fm.baseline import PCABaseline
from diffusion_fm.utils import load_config
cfg = load_config("configs/base.yaml")
xs, ys = make_subset(*load_split("train"), cfg["data"]["classes"], cfg["data"]["per_class_train"], seed=0)
X, Y = to_tensor(xs), torch.from_numpy(ys)
base = PCABaseline(40).fit(X, Y)
labels = torch.arange(5).repeat_interleave(8)
xb = base.sample(labels, seed=0)'''),
("code", '''fig, axes = plt.subplots(5, 8, figsize=(8, 5.2))
for i, ax in enumerate(axes.flat):
    ax.imshow(xb[i, 0], cmap="gray", vmin=-1, vmax=1); ax.axis("off")
plt.suptitle("Baseline ACP-gaussienne : formes reconnaissables mais floues et bruitées"); plt.show()'''),
("code", '''# Part de variance expliquée par les k premières composantes (classe 0)
Xc = X[Y == 0].flatten(1).numpy(); Xc = Xc - Xc.mean(0)
S = np.linalg.svd(Xc, compute_uv=False); ev = np.cumsum(S**2) / np.sum(S**2)
plt.figure(figsize=(5, 3)); plt.plot(ev[:150]); plt.axvline(40, ls="--", c="gray")
plt.xlabel("Nombre de composantes"); plt.ylabel("Variance expliquée cumulée"); plt.title("ACP, classe T-shirt"); plt.show()
print(f"40 composantes expliquent {ev[39]*100:.1f} % de la variance")'''),
("md", "Les scores chiffrés de cette baseline (FID-FM, précision de classe, diversité) sont calculés dans le notebook 04 avec exactement le même protocole que le modèle de diffusion."),
],
"03_modele.ipynb": [
("md", "# 03 — Le modèle de diffusion\n1. Le processus **direct** ajoute du bruit gaussien en 1 000 pas.\n2. Un **U-Net compact** apprend à prédire ce bruit, conditionné par le pas *t* et la classe.\n3. Pour générer, on part de bruit pur et on retire le bruit pas à pas."),
("code", SETUP),
("code", '''from diffusion_fm.utils import load_config, build, load_trained
from diffusion_fm.model import count_params
from diffusion_fm.data import load_split, make_subset, to_tensor
cfg = load_config("configs/base.yaml")
model, diff = build(cfg)
print(f"Paramètres du U-Net : {count_params(model):,}")
print(model)'''),
("code", '''# Processus direct : x_t = sqrt(ᾱ_t) x_0 + sqrt(1-ᾱ_t) ε
xs, _ = make_subset(*load_split("train"), cfg["data"]["classes"], 10, seed=0)
x0 = to_tensor(xs[:1]); torch.manual_seed(0); eps = torch.randn_like(x0)
ts = [0, 50, 100, 200, 400, 600, 800, 999]
fig, axes = plt.subplots(1, len(ts), figsize=(12, 1.8))
for ax, t in zip(axes, ts):
    ab = diff.alpha_bar[t]; xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    ax.imshow(xt[0, 0], cmap="gray", vmin=-1.5, vmax=1.5); ax.set_title(f"t={t}", fontsize=9); ax.axis("off")
plt.suptitle("Bruitage progressif (calendrier cosinus)"); plt.show()
plt.figure(figsize=(5, 2.8)); plt.plot(diff.alpha_bar); plt.xlabel("t"); plt.ylabel("ᾱ_t (part de signal)"); plt.show()'''),
("code", '''# Entraînement : ≈ 20 min sur CPU 2 cœurs, 1-2 min sur GPU T4.
# Mettre RUN_TRAINING = True pour ré-entraîner ; sinon on recharge le checkpoint existant.
RUN_TRAINING = False
if RUN_TRAINING or not os.path.exists(cfg["train"]["out"]):
    from diffusion_fm.train import main as train
    train("configs/base.yaml")'''),
("code", '''import pandas as pd
log = pd.read_csv("results/tables/train_log.csv")
plt.figure(figsize=(5, 3)); plt.plot(log.epoch, log.loss, marker="o"); plt.yscale("log")
plt.xlabel("Époque"); plt.ylabel("Perte MSE"); plt.title("Courbe d'apprentissage"); plt.show()
log.tail()'''),
("code", '''model, diff = load_trained(cfg)
y = torch.arange(5).repeat_interleave(6)
x = diff.sample(model, y, sampler="ddim", n_steps=50, w=3.0, seed=0)
fig, axes = plt.subplots(5, 6, figsize=(6, 5.2))
for i, ax in enumerate(axes.flat):
    ax.imshow(x[i, 0], cmap="gray", vmin=-1, vmax=1); ax.axis("off")
plt.suptitle("Échantillons du modèle entraîné (DDIM, 50 pas, w=3)"); plt.show()'''),
],
"04_evaluation.ipynb": [
("md", "# 04 — Évaluation\nToutes les mesures sont produites par `python -m diffusion_fm.evaluate` (≈ 35 min CPU) puis `python -m diffusion_fm.figures`. Ce notebook relit les résultats.\n\n* **FID-FM** : distance de Fréchet dans l'espace d'un classifieur Fashion-MNIST (↓).\n* **Précision de classe** : l'image générée est-elle reconnue dans la classe demandée ? (↑)\n* **Diversité relative** : écart moyen entre images d'une même classe, rapporté aux vraies images (1 = idéal).\n* **ms / image** et **NFE** (nombre d'appels au réseau) pour la vitesse."),
("code", SETUP),
("code", '''import pandas as pd, json
from IPython.display import Image, display
RUN_EVAL = False   # True pour tout recalculer
if RUN_EVAL or not os.path.exists("results/tables/eval_samplers.csv"):
    from diffusion_fm.evaluate import main as evaluate; evaluate("configs/base.yaml")
    from diffusion_fm.figures import main as figures; figures("configs/base.yaml")
df = pd.read_csv("results/tables/eval_samplers.csv"); df'''),
("code", '''display(Image("results/figures/03_compromis_pas.png"))
display(Image("results/figures/04_grilles_echantillonneurs.png"))'''),
("code", '''g = pd.read_csv("results/tables/eval_guidance.csv"); display(g)
display(Image("results/figures/05_guidance_courbes.png")); display(Image("results/figures/06_guidance_exemples.png"))'''),
("code", '''print(json.dumps(json.load(open("results/tables/memorisation.json")), indent=2))
display(Image("results/figures/08_memorisation_histogramme.png")); display(Image("results/figures/09_memorisation_paires.png"))'''),
("code", '''# Meilleur compromis : configuration la plus rapide dont le FID-FM reste à moins de 10 % du meilleur
d = df[df.method == "Diffusion"].copy()
best = d.fid_fm.min()
ok = d[d.fid_fm <= best * 1.10].sort_values("nfe")
print("Meilleur FID-FM :", best); ok.head()'''),
],
"05_demo.ipynb": [
("md", "# 05 — Démonstration\nChoisir une classe et un nombre de pas, afficher l'image et le temps de génération. L'application complète se lance avec `python demo/app.py` (ajouter `--share` sur Colab pour obtenir un lien public)."),
("code", SETUP),
("code", '''import time
from diffusion_fm.utils import load_config, load_trained
from diffusion_fm.data import CLASS_NAMES
cfg = load_config("configs/base.yaml"); model, diff = load_trained(cfg)
NAMES = [CLASS_NAMES[c] for c in cfg["data"]["classes"]]

def demo(classe="Bottine", sampler="dpmpp2m", steps=10, w=3.0, n=6, seed=0):
    y = torch.full((n,), NAMES.index(classe))
    t0 = time.perf_counter(); x = diff.sample(model, y, sampler=sampler, n_steps=steps, w=w, seed=seed)
    dt = time.perf_counter() - t0
    fig, axes = plt.subplots(1, n, figsize=(n * 1.3, 1.6))
    for i, ax in enumerate(axes): ax.imshow(x[i, 0], cmap="gray", vmin=-1, vmax=1); ax.axis("off")
    plt.suptitle(f"{classe} — {sampler}, {steps} pas, w={w} : {dt:.2f} s ({dt/n*1000:.0f} ms/image)", fontsize=9); plt.show()

for steps in [5, 10, 20, 50]:
    demo("Bottine", "ddim", steps)'''),
("code", '''demo("Sac", "dpmpp2m", 10)
demo("Pantalon", "ddpm", 50)'''),
("code", '''# Application interactive (décommenter pour lancer)
# !python demo/app.py --share'''),
],
}

for name, cells in notebooks.items():
    nbf.write(nb(cells), f"notebooks/{name}")
print("ok")
