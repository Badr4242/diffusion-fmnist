const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber, TableOfContents,
} = require("docx");

const FIG = "/home/claude/diffusion-fmnist/results/figures/";
const FONT = "Calibri";
const W = 9638; // largeur utile A4 avec marges de 2 cm (DXA)

const p = (text, opts = {}) => new Paragraph({
  spacing: { after: 120, line: 276 }, alignment: AlignmentType.JUSTIFIED, ...opts,
  children: Array.isArray(text) ? text : [new TextRun(text)],
});
const r = (t, o = {}) => new TextRun({ text: t, ...o });
const b = (t) => new TextRun({ text: t, bold: true });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (children) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 },
  children: typeof children === "string" ? [new TextRun(children)] : children });

function fig(file, widthIn, caption) {
  const [pw, ph] = sizes[file];
  const w = widthIn * 96, h = w * ph / pw;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG + file), transformation: { width: w, height: h },
        altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: caption, italics: true, size: 18, color: "555555" })] }),
  ];
}
const sizes = {
  "01_courbe_perte.png": [730, 486], "02_reel_baseline_diffusion.png": [1425, 456], "03_compromis_pas.png": [1621, 573],
  "04_grilles_echantillonneurs.png": [1425, 1234], "05_guidance_courbes.png": [1629, 547], "06_guidance_exemples.png": [1541, 340],
  "07_trajectoire_debruitage.png": [1239, 907], "08_memorisation_histogramme.png": [761, 532], "09_memorisation_paires.png": [1225, 383],
};

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, highlight = -1) {
  const mk = (cells, isHead, hl) => new TableRow({ tableHeader: isHead, children: cells.map((c, i) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: isHead ? { fill: "1F3B5C", type: ShadingType.CLEAR, color: "auto" } : hl ? { fill: "E8F3EC", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ keepNext: true, alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(c), bold: isHead || hl, color: isHead ? "FFFFFF" : "000000", size: 18 })] })],
  })) });
  return new Table({ width: { size: widths.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: widths,
    rows: [mk(header, true, false), ...rows.map((row, i) => mk(row, false, i === highlight))] });
}
const caption = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
  children: [new TextRun({ text: t, italics: true, size: 18, color: "555555" })] });

// ---------- données chiffrées (copiées des CSV de results/tables) ----------
const fr = (x, d = 1) => Number(x).toFixed(d).replace(".", ",");
const samplers = [
  ["Vraies images (référence)", "–", "–", "–", 7.23, 99.0, 0.98],
  ["Baseline ACP-gaussienne", "–", "–", 7.1, 178.12, 93.6, 0.72],
  ["DDPM", 1000, 2000, 1594.9, 28.42, 99.8, 0.74],
  ["DDPM", 100, 200, 161.1, 29.62, 100.0, 0.71],
  ["DDPM", 50, 100, 97.2, 32.34, 99.6, 0.70],
  ["DDPM", 10, 20, 18.2, 50.06, 100.0, 0.62],
  ["DDIM (η = 0)", 100, 200, 166.3, 24.54, 99.0, 0.80],
  ["DDIM (η = 0)", 50, 100, 80.0, 26.48, 99.0, 0.80],
  ["DDIM (η = 0)", 20, 40, 33.6, 32.09, 99.0, 0.79],
  ["DDIM (η = 0)", 10, 20, 16.7, 43.23, 98.8, 0.77],
  ["DDIM (η = 0)", 5, 10, 8.5, 80.09, 96.6, 0.74],
  ["DPM-Solver++ 2M", 50, 100, 86.7, 23.86, 99.0, 0.81],
  ["DPM-Solver++ 2M", 20, 40, 34.4, 24.54, 99.0, 0.82],
  ["DPM-Solver++ 2M", 10, 20, 16.8, 24.58, 99.2, 0.85],
  ["DPM-Solver++ 2M", 5, 10, 8.2, 61.92, 96.0, 0.90],
].map(([m, s, n, ms, fid, acc, div]) => [m, s, n, typeof ms === "number" ? fr(ms) : ms, fr(fid), fr(acc), fr(div, 2)]);

const guidance = [[0, 50, 537.44, 19.0, 1.50], [1, 50, 273.03, 79.4, 1.13], [2, 100, 53.21, 97.2, 0.89],
  [3, 100, 26.48, 99.0, 0.80], [5, 100, 40.78, 99.6, 0.76], [7, 100, 61.57, 100.0, 0.77]]
  .map(([w, n, f, a, d]) => [fr(w, 0), n, fr(f), fr(a), fr(d, 2)]);

const content = [
  // ---------- page de titre ----------
  new Paragraph({ spacing: { before: 600, after: 80 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "PROJETS D’IA GÉNÉRATIVE VISUELLE — PROJET 4", size: 20, color: "1F3B5C", bold: true })] }),
  new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: [new TextRun("Comprendre et accélérer la diffusion")] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 },
    children: [new TextRun({ text: "Un U-Net compact sur Fashion-MNIST, de 1 000 à 10 pas d’échantillonnage", size: 26, color: "444444" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 },
    children: [new TextRun({ text: "Réalisé par Badr Boulaid et Ilyass Kabbouri — Décembre 2026", size: 20, color: "666666" })] }),

  new Paragraph({ shading: { fill: "F1F5FA", type: ShadingType.CLEAR, color: "auto" }, spacing: { after: 60 },
    border: { left: { style: BorderStyle.SINGLE, size: 18, color: "1F3B5C", space: 8 } },
    children: [b("Résumé. "), r("Nous entraînons un modèle de diffusion débruitant de 0,55 million de paramètres sur 20 000 images de 5 classes de Fashion-MNIST, en 19 minutes sur un simple CPU. Nous comparons ensuite trois façons de retirer le bruit : DDPM, DDIM et DPM-Solver++ 2M, ainsi que l’intensité de la guidance sans classifieur. Avec DPM-Solver++, 10 pas d’échantillonnage donnent une qualité au moins égale à celle de DDPM avec 1 000 pas : FID-FM de 24,6 contre 28,4, et 99 % des images reconnues dans la bonne classe. La génération est environ 95 fois plus rapide. En dessous de 10 pas, la qualité se dégrade nettement. Une guidance w ≈ 3 offre le meilleur compromis entre fidélité à la classe et diversité. Nous ne détectons aucune recopie des images d’entraînement.")] }),

  h1("1. Introduction et objectifs"),
  p("Les modèles de diffusion produisent aujourd’hui les images génératives de meilleure qualité, mais ils sont lents. Pour générer, il faut appliquer un réseau de neurones des centaines de fois pour transformer un bruit pur en image. Ce projet suit la mission fixée par le guide : commencer sur de petites images, entraîner un U-Net compact, comparer plusieurs manières de retirer progressivement le bruit et étudier le compromis entre vitesse, qualité et diversité."),
  p([r("Nos questions sont précises. "), b("(1)"), r(" Combien de pas faut-il vraiment pour obtenir de bonnes images ? "), b("(2)"), r(" Quel échantillonneur en tire le meilleur parti ? "), b("(3)"), r(" Comment la guidance modifie-t-elle le respect de la classe et la diversité ? "), b("(4)"), r(" Le modèle recopie-t-il ses données ? Tout le travail tient sur Colab ou Kaggle. Il a même été réalisé sans GPU, ce qui montre son faible coût.")]),

  h1("2. Données"),
  p("Fashion-MNIST (Zalando, licence MIT) contient 70 000 images de vêtements en niveaux de gris de 28 × 28 pixels, réparties en 10 classes. Le guide recommande de commencer avec 10 000 à 20 000 images et 3 à 5 classes. Nous retenons donc 5 classes aux formes nettement distinctes : T-shirt/haut, Pantalon, Basket, Sac et Bottine. Le modèle de diffusion apprend sur 4 000 images par classe tirées au hasard, soit 20 000 images. Les 5 000 images de test officielles de ces classes ne servent qu’à l’évaluation. Les pixels sont ramenés dans l’intervalle [-1, 1], sans augmentation de données. Le script data/download.py télécharge les 30 Mo de données, qui ne sont pas versionnées dans Git."),

  h1("3. Méthode"),
  h2("3.1 Processus de diffusion"),
  p("Le processus direct ajoute du bruit en T = 1 000 étapes : x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε, avec ε gaussien. Nous utilisons le calendrier cosinus de Nichol et Dhariwal, qui détruit l’information plus progressivement que le calendrier linéaire d’origine. Le réseau ε_θ(x_t, t, y) apprend à retrouver le bruit ε, avec une simple erreur quadratique comme perte."),
  h2("3.2 U-Net compact"),
  p("Le U-Net comporte trois niveaux de résolution (28 → 14 → 7 pixels) avec 16, 32 et 64 canaux. Chaque bloc résiduel reçoit le pas de temps et la classe sous forme d’un plongement de dimension 128, qui module l’activation (échelle et décalage). Une couche d’auto-attention est placée à la résolution 7 × 7. Le modèle compte 548 273 paramètres, soit 2,2 Mo. Nous avons d’abord testé une version à 32 canaux (1,9 M de paramètres), mais elle était 3 fois plus lente par pas d’entraînement. La version réduite a permis 20 époques dans notre budget."),
  p("L’entraînement utilise AdamW, un taux d’apprentissage maximal de 4·10⁻⁴ avec calendrier OneCycle, des lots de 128 et 20 époques (3 120 itérations). Les poids sont moyennés par EMA (0,999). Il a duré 19 minutes sur 2 cœurs de CPU, et la perte passe de 0,52 à 0,079 (figure 1 du notebook 03). Sur un GPU T4, il faudrait environ une à deux minutes, avec moins de 1 Go de mémoire, loin de la limite de 12 Go."),
  h2("3.3 Guidance sans classifieur"),
  p("Pendant l’entraînement, la classe est remplacée par une classe « vide » dans 10 % des cas. Le même réseau sait donc prédire le bruit avec ou sans condition. À la génération, on combine les deux : ε̂ = ε_vide + w · (ε_classe − ε_vide). w = 0 donne un modèle inconditionnel et w = 1 le modèle conditionnel pur. w > 1 accentue le respect de la classe, au prix de deux passes du réseau par pas."),
  h2("3.4 Trois échantillonneurs"),
  bullet([b("DDPM (ancestral). "), r("À chaque pas, on estime l’image propre puis on réinjecte un bruit aléatoire. Utilisé ici avec des pas espacés régulièrement quand on en saute.")]),
  bullet([b("DDIM (η = 0). "), r("Même modèle, mais trajectoire déterministe sans bruit réinjecté. Le même bruit de départ donne toujours la même image, ce qui permet de sauter des pas.")]),
  bullet([b("DPM-Solver++ 2M. "), r("Solveur d’ordre 2 de l’équation différentielle sous-jacente. Il réutilise la prédiction du pas précédent pour corriger la direction, ce qui réduit l’erreur pour un même nombre de pas.")]),
  p("Les trois méthodes utilisent exactement le même réseau entraîné. Seule la manière de parcourir les pas change."),
  h2("3.5 Baseline"),
  p("Comme point de comparaison sans réseau de neurones, nous modélisons chaque classe par une gaussienne dans l’espace de ses 40 premières composantes principales (ACP). Cette méthode est très rapide, mais produit des images floues et moyennes."),

  h1("4. Protocole d’évaluation"),
  p("Le FID classique repose sur le réseau Inception-v3, entraîné sur des photos couleur, et n’a pas de sens pour des images 28 × 28 en niveaux de gris. Nous avons donc entraîné un petit CNN sur les 30 000 images d’entraînement des 5 classes. Il atteint 98,3 % de précision sur le test. Ses caractéristiques (128 dimensions) servent à quatre mesures :"),
  bullet([b("FID-FM ↓ : "), r("distance de Fréchet entre les caractéristiques des 5 000 vraies images de test et celles des images générées ;")]),
  bullet([b("Précision de classe ↑ : "), r("part des images générées que le CNN range dans la classe demandée ;")]),
  bullet([b("Diversité relative : "), r("distance moyenne entre images d’une même classe, divisée par celle des vraies images (1 = aussi varié que les données) ;")]),
  bullet([b("Vitesse : "), r("millisecondes par image (lot de 500, CPU) et nombre d’évaluations du réseau (NFE).")]),
  p("Chaque configuration génère 500 images (100 par classe) à partir des mêmes bruits initiaux. Comme le FID dépend de l’effectif, nous calculons aussi la valeur obtenue avec 500 vraies images d’entraînement : 7,2. C’est le meilleur score atteignable avec ce protocole. Ces chiffres ne sont pas comparables aux FID publiés dans la littérature."),

  h1("5. Résultats"),
  h2("5.1 Qualité visuelle"),
  ...fig("02_reel_baseline_diffusion.png", 5.9, "Figure 1 — Vraies images, baseline ACP et diffusion (DDIM, 50 pas, w = 3). Une classe par ligne."),
  p("La baseline produit des silhouettes moyennes et floues, notamment pour les sacs. Le modèle de diffusion génère des formes nettes et variées : motifs sur les T-shirts, anses de sacs, semelles et lacets. Le FID-FM passe de 178 pour la baseline à 26 pour la diffusion."),
  h2("5.2 Compromis vitesse / qualité"),
  ...fig("03_compromis_pas.png", 6.3, "Figure 2 — FID-FM, précision de classe et temps de génération selon le nombre de pas (échelles logarithmiques)."),
  p([r("Le tableau 1 (ci-dessous) montre trois résultats nets. D’abord, "), b("DDPM gagne peu au-delà de 100 pas"), r(" : son FID-FM passe de 29,6 à 28,4 entre 100 et 1 000 pas, pour un temps multiplié par 10. Ensuite, "), b("les méthodes déterministes sont plus efficaces"), r(" : DDIM avec 50 pas (26,5) fait déjà mieux que DDPM avec 1 000 pas. Enfin, "), b("DPM-Solver++ atteint un plateau dès 10 pas"), r(" (24,6, contre 24,5 à 20 pas et 23,9 à 50 pas). Il génère une image en 17 ms, contre 1 595 ms pour DDPM avec 1 000 pas, soit une accélération d’environ 95 fois avec une qualité au moins égale. Pour une seule image, comme dans la démo, la latence passe de 4,2 s à 0,05 s.")]),
  p("À 5 pas, toutes les méthodes se dégradent : FID-FM de 62 à 80 et précision de 96 %. La diversité plus élevée de DPM-Solver++ à 5 pas (0,90) vient en réalité d’artefacts et de bruit résiduel, pas d’une vraie variété (figure 3, colonne de gauche). Il faut donc toujours lire la diversité avec le FID. Avec peu de pas, DDPM donne des images lisses et peu variées (diversité 0,62 à 10 pas), car chaque grand saut réinjecte du bruit que le pas suivant ne peut pas corriger."),
  table(["Méthode", "Pas", "NFE", "ms / image", "FID-FM ↓", "Précision %", "Diversité"], samplers,
    [2700, 800, 900, 1200, 1300, 1400, 1338], 13),
  caption("Tableau 1 — Résultats complets (guidance w = 3, 500 images par ligne). En vert : le meilleur compromis."),
  ...fig("04_grilles_echantillonneurs.png", 5.6, "Figure 3 — Mêmes bruits de départ, trois échantillonneurs et plusieurs nombres de pas."),
  p("Les grilles DDIM et DPM-Solver++ illustrent bien le caractère déterministe de ces méthodes : une même graine donne presque la même image quel que soit le nombre de pas, seule la netteté change. Avec DDPM, chaque nombre de pas donne des images différentes à cause du bruit réinjecté."),

  h2("5.3 Effet de la guidance"),
  ...fig("05_guidance_courbes.png", 6.6, "Figure 4 — FID-FM, précision et diversité selon l’intensité de guidance w (DDIM, 50 pas)."),
  table(["w", "NFE", "FID-FM ↓", "Précision %", "Diversité"], guidance, [1500, 1500, 2200, 2200, 2238], 3),
  caption("Tableau 2 — Effet de la guidance (DDIM, 50 pas). w = 0 : modèle inconditionnel, la précision n’a alors pas de sens."),
  ...fig("06_guidance_exemples.png", 6.4, "Figure 5 — Exemples pour w = 0, 1, 3 et 7 (une classe par ligne, mêmes bruits)."),
  p([r("La guidance est "), b("indispensable avec ce petit modèle"), r(". Sans elle (w = 1), 20 % des images ne sont pas reconnues dans la bonne classe, et beaucoup sont des formes ambiguës ou déformées (figure 5). Le FID-FM atteint alors 273. Il est très élevé parce que les caractéristiques d’un classifieur réagissent fortement aux images ambiguës. Avec w = 3, le FID-FM tombe à 26,5 et la précision monte à 99 %. Au-delà, la précision progresse encore (100 % à w = 7), mais le FID-FM remonte à 41 puis 62 et la diversité baisse. Les images deviennent trop contrastées et stéréotypées. C’est le compromis classique entre fidélité et diversité. Notre valeur optimale est w ≈ 3.")]),

  h2("5.4 Robustesse des mesures"),
  p("Nous avons répété trois configurations avec trois autres graines. DPM-Solver++ 10 pas donne 22,5 ± 0,7, DDIM 10 pas 41,0 ± 1,1 et DDIM 50 pas 26,8 ± 1,6. L’écart-type est de l’ordre de 1 à 2 points de FID-FM. Les différences entre DPM-Solver++ 10 pas et DDIM 10 pas (environ 18 points) et entre DDPM 1 000 pas et DPM-Solver++ 10 pas (environ 4 à 6 points) dépassent nettement cette variabilité. En revanche, les écarts de moins de 2 points, par exemple entre 10, 20 et 50 pas de DPM-Solver++, ne sont pas significatifs."),

  h2("5.5 Le modèle recopie-t-il ses données ?"),
  ...fig("08_memorisation_histogramme.png", 3.6, "Figure 6 — Distance au plus proche voisin d’entraînement : images générées (bleu) contre vraies images de test (gris)."),
  p("Pour chaque image générée, nous cherchons l’image d’entraînement la plus proche en pixels. La distance médiane vaut 7,6 pour les images générées et 7,1 pour de vraies images de test, que le modèle n’a jamais vues. Les images générées ne sont donc pas plus proches des données d’entraînement que de nouvelles images réelles. Aucune n’est plus proche que le 1 % des images de test les plus proches. Les cas les plus proches sont des pantalons et des baskets, des classes très uniformes où de nombreuses images réelles se ressemblent déjà (figure 9 du dépôt)."),

  h1("6. Démonstration"),
  p("L’application Gradio (demo/app.py) permet de choisir une classe, un échantillonneur, un nombre de pas (2 à 200), la guidance, le nombre d’images et la graine. Elle affiche les images, le temps de génération, le nombre d’évaluations du réseau et le débruitage étape par étape de la première image. Elle se lance avec python demo/app.py, en ajoutant --share sur Colab pour obtenir un lien public. Le dépôt contient une capture d’écran et une animation GIF du débruitage."),

  h1("7. Limites"),
  bullet("Images de 28 × 28 en niveaux de gris et 5 classes seulement. Les classes proches (pull, manteau, chemise) n’ont pas été testées."),
  bullet("Le FID-FM dépend du classifieur choisi. Il est utile pour comparer nos configurations entre elles, mais pas avec d’autres travaux. Avec 500 images, sa variance est d’environ 1 à 2 points."),
  bullet("Le modèle reste sous-entraîné, avec 20 époques sur CPU. Le besoin d’une forte guidance l’indique. Un entraînement plus long améliorerait probablement le modèle conditionnel pur (w = 1)."),
  bullet("Les temps sont mesurés sur CPU. Sur GPU, les valeurs absolues seraient beaucoup plus faibles, mais les rapports entre méthodes devraient rester proches, car le coût est proportionnel au nombre d’évaluations."),
  bullet("Le contrôle de mémorisation, en distance de pixels, ne détecte pas les copies légèrement décalées ou transformées."),

  h1("8. Éthique et coût"),
  p("Fashion-MNIST est public (licence MIT) et ne contient ni personne ni donnée personnelle. Le modèle est trop petit pour produire des images trompeuses, et la démo signale que ses images sont synthétiques. Les techniques étudiées sont toutefois celles des grands générateurs. Ceux-ci posent d’autres questions : hypertrucages, droits d’auteur des images d’entraînement, biais (détails dans docs/ETHIQUE.md). Sur le plan environnemental, passer de 1 000 à 10 pas divise par environ 100 l’énergie de chaque génération. C’est l’intérêt pratique principal de ce travail."),

  h1("9. Conclusion et perspectives"),
  p("Un petit U-Net entraîné en 19 minutes sur CPU suffit pour étudier la diffusion de bout en bout. Notre résultat principal est que le nombre de pas n’est pas une propriété du modèle, mais de l’échantillonneur. Avec le même réseau, DPM-Solver++ obtient en 10 pas la qualité de DDPM en 1 000 pas. La guidance sans classifieur, réglée vers w ≈ 3, est le second levier essentiel."),
  p("Plusieurs suites sont possibles : passer à CIFAR-10 en couleur, comme le guide le propose ; entraîner plus longtemps pour réduire le besoin de guidance ; tester DDIM avec η > 0 et la distillation progressive pour descendre sous 5 pas ; mesurer le temps sur GPU."),

  h1("Références"),
  ...[
    "Ho, J., Jain, A., Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. NeurIPS.",
    "Song, J., Meng, C., Ermon, S. (2021). Denoising Diffusion Implicit Models. ICLR.",
    "Nichol, A., Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models. ICML.",
    "Ho, J., Salimans, T. (2022). Classifier-Free Diffusion Guidance. NeurIPS Workshop.",
    "Lu, C. et al. (2022). DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models. arXiv:2211.01095.",
    "Heusel, M. et al. (2017). GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID). NeurIPS.",
    "Xiao, H., Rasul, K., Vollgraf, R. (2017). Fashion-MNIST. arXiv:1708.07747.",
  ].map((t) => new Paragraph({ numbering: { reference: "refs", level: 0 }, spacing: { after: 60 }, children: [new TextRun({ text: t, size: 20 })] })),
];

const doc = new Document({
  creator: "Badr Boulaid, Ilyass Kabbouri", title: "Comprendre et accélérer la diffusion",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 44, bold: true, color: "1F3B5C" }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true, color: "1F3B5C" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true, color: "2A6FDB" }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "refs", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "[%1]", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 540 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Projet 4 — Diffusion sur Fashion-MNIST — page ", size: 16, color: "888888" }),
        new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "888888" })] })] }) },
    children: content,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(process.argv[2], buf);
  console.log("ok");
});
