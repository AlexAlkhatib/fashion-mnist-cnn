# 👗 Fashion MNIST Classification

**10 classes de vêtements, 9 modèles comparés, chaque figure interprétée.**

Notebook : [`fashion-mnist.ipynb`](fashion-mnist.ipynb) · Données : Fashion-MNIST (Zalando Research) · Licence : MIT

---

## 📌 Objectif

Classer des images **28×28 en niveaux de gris** de vêtements et d'accessoires en 10 catégories,
en répondant à trois questions :

1. **Jusqu'où va la feature engineering « manuelle » ?** → descripteurs morphologiques, HOG, PCA, t-SNE.
2. **Qu'apporte réellement le deep learning ?** → MLP, CNN, CNN augmenté, transfer learning VGG16.
3. **Où le modèle se trompe-t-il, et pourquoi ?** → matrices de confusion, analyse d'erreurs, Grad-CAM.

Chaque visualisation du notebook est suivie d'une cellule **« Lecture »** qui explique ce
qu'elle montre et ce que cela implique pour la modélisation. Les tableaux de résultats sont
générés **à partir des métriques réellement calculées** (aucun chiffre saisi à la main).

---

## 📂 Dataset

| | |
|---|---|
| Source | `tf.keras.datasets.fashion_mnist` (original : [Kaggle / Zalando](https://www.kaggle.com/datasets/zalando-research/fashionmnist)) |
| Train / Test | 60 000 / 10 000 images |
| Split utilisé | 50 000 entraînement · 10 000 validation · 10 000 test officiel |
| Format | 28×28, niveaux de gris, uint8 (0–255) |
| Classes | 10, **parfaitement équilibrées** (6 000 par classe en train, 1 000 en test) |

| Label | Classe | Label | Classe |
|---|---|---|---|
| 0 | T-shirt/Top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

**Contrôle qualité** (section 2 du notebook) : aucune valeur manquante, aucun label hors
`0–9`, aucun doublon exact → pas de nettoyage lourd nécessaire. Les images sont déjà
**centrées et recadrées** par les auteurs du dataset : on ne refait pas de recadrage (cela
détruirait l'échelle relative des objets).

---

## 🗂️ Structure du notebook

| # | Section | Contenu |
|---|---|---|
| 0 | Environnement | seeds, versions, helpers communs (courbes, matrices, galeries) |
| 1 | Chargement & qualité | audit des formes, dtypes, plages, NaN, doublons |
| 2 | Analyse exploratoire | galerie par classe, distribution, histogramme des intensités, prototypes moyens, variabilité intra-classe |
| 3 | **Feature engineering** | 18 descripteurs morphologiques, HOG (288), PCA (100), t-SNE, normalisation, data augmentation |
| 4 | Baselines ML | régression logistique (4 jeux de features) + RandomForest |
| 5 | Deep learning | MLP, CNN, CNN + augmentation, transfer learning VGG16 |
| 6 | Comparaison finale | tableau, accuracy/coût, courbes de validation superposées |
| 7 | Analyse d'erreurs | paires confondues, F1 par classe, images mal classées, calibration |
| 8 | Interprétabilité | Grad-CAM sur le meilleur CNN |
| 9 | Conclusion | synthèse chiffrée, pistes, limites |

---

## 🧪 Feature engineering

### 1. Descripteurs morphologiques (18 features, sans apprentissage)

| Feature | Ce qu'elle mesure |
|---|---|
| `intensite_moy`, `intensite_std`, `intensite_max` | contraste global de l'image |
| `aire_active` | proportion de pixels « objet » (> 20 % d'intensité) |
| `luminosite_objet` | intensité moyenne **à l'intérieur** de l'objet |
| `centre_y`, `centre_x` | centre de masse (position de l'objet) |
| `dispersion_y`, `dispersion_x` | étalement spatial autour du centre de masse |
| `bbox_h`, `bbox_w`, `ratio_bbox` | boîte englobante : hauteur, largeur, aspect |
| `remplissage_bbox` | compacité de l'objet dans sa boîte englobante |
| `elongation` | dispersion verticale / horizontale |
| `symetrie_h` | 1 − écart à l'image miroir (symétrie gauche-droite) |
| `haut_moins_bas` | différence d'intensité haut / bas (manches, jambes) |
| `grad_horizontal`, `grad_vertical` | énergie des contours horizontaux / verticaux |

### 2. HOG — 288 features

Histogram of Oriented Gradients (8 orientations, cellules 7×7, blocs 2×2, normalisation L2-Hys) :
il capture la **texture de contour** que les descripteurs globaux ignorent (coutures, lacets, cols).

### 3. PCA — 100 composantes

Compression non supervisée des 784 pixels. Le notebook mesure la variance expliquée cumulée et
affiche les **eigen-vêtements** (les 10 premières directions), interprétables comme des motifs
de forme/position.

### 4. t-SNE — visualisation

Projection non linéaire (sur 50 composantes PCA) pour observer les **amas de classes** et le
chevauchement des hauts. Utilisée uniquement pour l'analyse, jamais comme feature.

### 5. Data augmentation (le feature engineering du CNN)

`RandomFlip`, `RandomRotation(±3°)`, `RandomZoom(±10 %)`, `RandomTranslation(±8 %)`,
`RandomContrast(±10 %)` — placées **dans le modèle**, donc actives à l'entraînement seulement.

---

## 📊 Visualisations et ce qu'elles apprennent

| Figure | Enseignement |
|---|---|
| Galerie 4 exemples × 10 classes | forte variabilité intra-classe, hauts difficilement séparables |
| Distribution des classes | jeu équilibré → accuracy légitime, baseline = 10 % |
| Histogramme des intensités + carte des pixels actifs | signal creux, fond majoritaire, centre toujours actif → convolutions + PCA pertinentes |
| Prototypes moyens par classe | silhouettes nettes pour les classes faciles, prototypes flous et corrélés pour les hauts |
| Corrélations entre prototypes | les confusions Shirt/Pullover/Coat sont **structurelles** |
| Variabilité intra-classe | l'ordre d'hétérogénéité **prédit** l'ordre du F1 par classe |
| Boxplots des features morphologiques | chaque feature isole une **famille** d'objets, aucune ne sépare les 10 classes |
| Scree plot + eigen-vêtements | variance concentrée → variété de faible dimension |
| t-SNE | amas nets pour chaussures/sacs/pantalons, continuum pour les hauts |
| HOG visualisé | les contours portent l'information absente des descripteurs globaux |
| Grille d'augmentation | transformations réalistes, flip horizontal discutable (à tester) |
| Courbes d'apprentissage (×4) | convergence, écart train/validation, époque optimale |
| Matrices de confusion (×6) | erreurs concentrées sur les hauts, jamais inter-familles |
| F1 par classe | Shirt = classe la plus faible |
| Erreurs illustrées + calibration | erreurs ambiguës même pour un humain ; confiance bien corrélée à l'exactitude |
| Grad-CAM | le modèle regarde l'objet, pas le fond |

---

## 🎯 Résultats

Évaluation sur les **10 000 images de test officielles**, mêmes métriques pour tous les modèles.
Les modèles classiques sont entraînés sur un sous-échantillon stratifié de 20 000 images
(maîtrise du coût CPU) ; les réseaux de neurones sur les 50 000 images d'entraînement.

| Modèle | Famille | Accuracy | F1 macro | Top-3 | Paramètres | Temps |
|---|---|---|---|---|---|---|
| **CNN (32-32-64-128)** | Deep learning | 92.04% | 0.9206 | 99.44% | 906 922 | 431 s |
| **CNN + augmentation** | Deep learning | 88.93% | 0.8892 | 98.92% | 906 922 | 707 s |
| **MLP dense** | Deep learning | 86.78% | 0.8641 | 98.75% | 236 682 | 14 s |
| **LogReg — morphologiques + HOG (306)** | ML classique | 84.65% | 0.8458 | 98.62% | — | 31 s |
| **RandomForest — morphologiques + HOG (306)** | ML classique | 84.20% | 0.8415 | 98.12% | — | 9 s |
| **LogReg — PCA(50) des pixels** | ML classique | 82.54% | 0.8245 | 97.82% | — | 2 s |
| **LogReg — pixels bruts (784)** | ML classique | 81.45% | 0.8137 | 97.20% | — | 16 s |
| **VGG16 (transfert gelé)** | Deep learning | 81.16% | 0.8132 | 97.21% | 14 719 818 | 187 s |
| **LogReg — morphologiques (18)** | ML classique | 76.37% | 0.7599 | 96.17% | — | 1 s |

### Lecture des résultats

* **Meilleur modèle : CNN (32-32-64-128)** — accuracy **92.04%**, F1 macro
  0.9206, top-3 99.44%.
* **Meilleur modèle classique : LogReg — morphologiques + HOG (306)** — 84.65%. L'écart avec le
  deep learning est de **+7.4 points** : c'est le gain attribuable aux convolutions.
* **Top-3 vs accuracy** : 99.44% contre 92.04% → la bonne classe est
  presque toujours dans les 3 premières probabilités, ce qui rend le modèle exploitable en
  ré-ordonnancement ou en tri assisté.
* **Coût** : le CNN (906,922 paramètres) atteint 92.04% contre
  81.16% pour VGG16 gelé et ses 14,719,818 paramètres →
  **le petit modèle entraîné de zéro gagne**.
* **Erreur résiduelle** : confusions **intra-famille** (Shirt ↔ Pullover ↔ Coat ↔ T-shirt/Top,
  Sandal ↔ Sneaker ↔ Ankle boot). Aucune confusion absurde (jamais Bag ↔ Ankle boot) :
  l'erreur reste « dans le bon rayon ».

Un export brut est disponible dans [`resultats_modeles.csv`](resultats_modeles.csv).

---

## 🔬 Interprétabilité

* **Analyse d'erreurs** : top des paires confondues, F1 par classe, 10 erreurs illustrées,
  distribution de la confiance et courbe de fiabilité (accuracy réelle par tranche de confiance).
* **Grad-CAM** sur le meilleur CNN : les zones chaudes se concentrent sur l'objet
  (épaules/manches, semelle, anses) et non sur le fond → pas de raccourci d'apprentissage.

---

## ▶️ Exécution

```bash
python -m venv .venv && source .venv/bin/activate
pip install "tensorflow-cpu==2.17.0" "numpy<2" scikit-learn scikit-image pandas matplotlib seaborn jupyter
jupyter lab fashion-mnist.ipynb
```

Le notebook télécharge Fashion-MNIST et les poids VGG16 automatiquement (première exécution).
Sur CPU 2 cœurs : ~40 min. Sur GPU : quelques minutes.

**Versions testées** (cellule d'annexe du notebook) : Python 3.12, TensorFlow 2.17, NumPy 1.26,
pandas, scikit-learn 1.9, scikit-image 0.24.

---

## 📈 Reproductibilité

* `SEED = 42` fixé pour Python, NumPy et TensorFlow (`keras.utils.set_random_seed`).
* Split stratifié, jeu de test unique et identique pour tous les modèles.
* `EarlyStopping` (restauration des meilleurs poids) + `ReduceLROnPlateau` : le nombre
  d'époques n'a pas à être deviné, et aucun surapprentissage n'est laissé filer.
* Les résultats sont accumulés dans un objet `RESULTS` puis exportés en CSV.

---

## ⚠️ Limites

* Entraînements sur CPU → nombre d'époques borné : les modèles ne sont pas totalement convergés.
* Modèles classiques entraînés sur 20 000 images (sur 60 000) pour contenir le coût.
* Aucune recherche d'hyperparamètres systématique : les architectures sont des références
  raisonnables, pas des optima.
* Le flip horizontal de l'augmentation est discutable sur certaines classes (asymétries).

---

## ✨ Pistes d'amélioration

| Piste | Gain attendu | Coût |
|---|---|---|
| Fine-tuning partiel (VGG16, EfficientNet-B0, MobileNetV2) | ++ | GPU |
| Test-time augmentation (TTA) | +0,2–0,5 pt | ×8 inférence |
| Mixup / CutMix | +0,3–0,8 pt | faible |
| Label smoothing | +0,2–0,4 pt + meilleure calibration | nul |
| Recherche d'hyperparamètres (Keras Tuner / Optuna) | +0,5–1 pt | élevé |
| Ensemble CNN + RandomForest | +0,3–0,6 pt | moyen |
| Distillation vers TFLite / déploiement Streamlit | 0 pt, inférence ×10 plus rapide | moyen |

---

## 🚀 Technologies

Python · NumPy · pandas · Matplotlib · Seaborn · scikit-learn · scikit-image ·
TensorFlow / Keras

---

## 👤 Auteur

**Alex Alkhatib** — Deep Learning, classification d'images (Fashion MNIST)

## 📄 Licence

MIT License — Copyright (c) 2025 Alex Alkhatib
