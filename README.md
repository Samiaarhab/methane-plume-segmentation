# Segmentation de panaches de méthane (STARCOP, AVIRIS-NG)

Détection de panaches de méthane sur des images hyperspectrales aéroportées (AVIRIS-NG, 125 bandes, tuiles 512 × 512), avec un CNN (U-Net) et du transfer learning, comparé à la référence physique **mag1c**.

- Données : [STARCOP](https://huggingface.co/previtus) (Hugging Face, accès sur demande).
- Article : Růžička et al., *Semantic segmentation of methane plumes with hyperspectral machine learning models*, Scientific Reports, 2023.
- Projet du module Deep Learning (équipe de 3).

## Résultats (F1 sur le test, seuil choisi sur la validation)

Tous les modèles sont entraînés sur **500 tuiles** des 3 425 disponibles (408 en entraînement, 92 en validation), sauf la ligne « 1300 tuiles ». Le test (342 tuiles) n'a été utilisé **qu'une fois**, à la fin. Le meilleur epoch et le seuil de décision sont choisis sur la validation (split par survol, aucune tuile d'un même survol des deux côtés).

| Modèle | mag1c en entrée | F1 test | Précision | Rappel |
|---|---|---|---|---|
| mag1c seul (référence, seuil choisi sur la validation) | – | 0,223 | 0,150 | 0,433 |
| **Ensemble de 3 mini U-Net + TTA** | oui | **0,654** | 0,543 | 0,824 |
| mini U-Net, seed 0 / 1 / 2 | oui | 0,590 / 0,617 / 0,666 | | |
| ResNet-18 Sentinel-2, début dégelé | oui | 0,586 | 0,453 | 0,827 |
| ResNet-18 Sentinel-2, tout dégelé | oui | 0,511 | 0,385 | 0,761 |
| ResNet-18 ImageNet, fin dégelée | oui | 0,469 | 0,343 | 0,743 |
| ResNet-18 ImageNet, début / tout dégelé | oui | 0,417 / 0,414 | | |
| ResNet-18 from scratch | oui | 0,394 | 0,260 | 0,813 |
| LoRA ImageNet / Sentinel-2 | oui | 0,384 / 0,324 | | |
| mini U-Net, 1300 tuiles | **non** | 0,366 | 0,317 | 0,434 |
| mini U-Net, 500 tuiles, 2 seeds | **non** | 0,265 / 0,172 | | |
| mini U-Net pré-entraîné (auto-supervisé), tout dégelé | non | 0,240 | 0,186 | 0,337 |
| mini U-Net pré-entraîné, encodeur gelé | non | 0,035 | | |

Tous les chiffres : `results/125bandes/` (`results_test_125.csv`, `results_test_more.csv`, `results_ensemble.csv`, historiques d'entraînement, logs).

Ce que les résultats montrent :
- Le CNN qui reçoit mag1c en entrée **affine mag1c** : F1 0,65 contre 0,22 pour mag1c seuillé seul (`results/125bandes/results_mag1c_test.csv`, calculé par `src/mag1c_test.py` sur les mêmes 342 tuiles, seuil choisi sur la validation). Le gain vient surtout de la précision (0,54 contre 0,15) : le réseau retire des fausses alertes. mag1c est calculé à partir du spectre de la tuile, sans étiquette, et est disponible à l'inférence : ce n'est pas une fuite. Mais ce modèle ne remplace pas mag1c, il s'appuie dessus.
- **Transfer learning** (ResNet-18, mêmes réglages pour les 9 runs) : Sentinel-2 (0,586) > ImageNet (0,469) > from scratch (0,394). Chaque bande AVIRIS reçoit le filtre de la bande Sentinel-2 la plus proche ; Sentinel-2 n'ayant que deux bandes dans l'infrarouge court (≈ 1610 et 2190 nm), les bandes AVIRIS de cette zone partagent le même filtre de départ. Avec une seule seed par run, ce classement est une tendance, pas une preuve : seul l'écart entre le meilleur run Sentinel-2 et from scratch (0,19) dépasse nettement la variation entre seeds.
- **Sans mag1c**, le CNN à 500 tuiles est au niveau de mag1c seul (0,17 et 0,27 contre 0,22). Avec 1300 tuiles à budget de calcul égal, il passe à 0,37, au-dessus de mag1c seul (une seule seed).
- Le pré-entraînement auto-supervisé (reconstruction de bandes masquées sur des tuiles sans panache) accélère l'apprentissage mais ne dépasse pas l'entraînement de zéro ; l'encodeur gelé est inutilisable.

Limites : seulement 500 tuiles d'entraînement sur 3 425 (contrainte de temps et de disque) ; une seule seed pour les ResNet et pour le run à 1300 tuiles ; le mini U-Net avec mag1c est entraîné avec `pos_weight` 1, les ResNet et les mini U-Net sans mag1c avec `pos_weight` 3, donc ces familles ne se comparent pas directement entre elles ; avec 92 tuiles de validation, le choix de l'epoch et du seuil est instable (certains ResNet passent de 0,65 en validation à 0,41 en test ; mag1c seul passe lui-même de 0,35 à 0,22, le test est plus difficile) ; le test contient peu de panaches, donc les écarts de quelques centièmes sont dans le bruit (le mini U-Net varie de ± 0,04 d'une seed à l'autre). Le TTA seul n'apporte pas de gain régulier ; le gain de l'ensemble vient de la moyenne des modèles. Les masques de STARCOP ont probablement été construits en s'appuyant sur des cartes mag1c : les étiquettes sont donc corrélées avec cette entrée, ce qui favorise les modèles qui la reçoivent.

## Méthode

- **Entrées** : 125 bandes (≈ 380–2500 nm), avec ou sans la carte mag1c (126 canaux). Normalisation par canal, statistiques calculées sur le train uniquement.
- **Perte** : Focal-Tversky (α = 0,3, β = 0,7, γ = 0,75), `pos_weight` 1 ou 3 (0,18 % de pixels de panache).
- **Optimisation** : AdamW (weight decay 1e-4), learning rate 1e-3 avec OneCycle, batch 8, 100 epochs (40 pour les runs à 1300 tuiles et pour l'affinage du pré-entraînement : même nombre de pas à 1300 tuiles), BatchNorm, biais initial de sortie à 0,01, augmentation par retournements et rotations de 90°.
- **Sélection** : meilleur epoch et seuil de décision sur la validation (pas d'arrêt anticipé : le schedule OneCycle suit un horizon fixe, on garde le meilleur checkpoint).
- **Modèles** : mini U-Net maison (7,8 M de paramètres) ; U-Net à encodeur **ResNet-18** (`--arch resnet18`) initialisé ImageNet, Sentinel-2 (SSL4EO-S12) ou aléatoire, avec les stratégies `all`, `first`, `last`, `lora` ; mini U-Net initialisé par pré-entraînement auto-supervisé (`src/pretrain_ssl.py`).

## Reproduire

```bash
pip install torch segmentation-models-pytorch huggingface_hub rasterio numpy
export HF_TOKEN=...                       # accès aux jeux STARCOP
python data_prep/fetch_full.py --csv data_prep/liste_tuiles.csv --out data/
cd src
python train_seg.py --data ../data/train --out ../runs/p125_m_pw1 --epochs 100 \
    --model mini --loss focal_tversky --inputs bands+mag1c --pos-weight 1
TEST_DIR=../data/test python eval_test.py ../runs/p125_m_pw1   # -> ../results_test.csv
python ensemble_tta.py ../runs/p125_m_pw1 ../runs/p125_m_pw1_s1 ../runs/p125_m_pw1_s2
```

Les commandes exactes de toutes les expériences (graines, transfer learning, pré-entraînement) sont dans `scripts/run_125.sh` et `scripts/run_125_suite_v3.sh` ; `scripts/relance_oom.sh` relance des runs qui avaient manqué de mémoire GPU.

## Charger un modèle fourni

Les poids des meilleurs modèles sont dans `models/` (`p125_m_pw1`, `_s1`, `_s2` : mini U-Net avec mag1c ; `q1300_m_b_pw3` : sans mag1c, 1300 tuiles).

```python
import sys, json, numpy as np, torch
sys.path.insert(0, "src")
from mini_unet import MiniUNet

run = "models/p125_m_pw1"
o, nz = json.load(open(f"{run}/options.json")), np.load(f"{run}/norm.npz")
model = MiniUNet(n_bands=len(nz["mean"]), base=o["base"], batchnorm=not o["no_bn"],
                 prior=o["prior"], dropout=o["dropout"])
model.load_state_dict(torch.load(f"{run}/best.pt", map_location="cpu")); model.eval()
```

Les entrées doivent être normalisées avec `mean` et `std` de `norm.npz`.

## Structure

```
src/         modèles, entraînement, évaluation, ensemble + TTA, pré-entraînement
scripts/     enchaînements d'expériences
data_prep/   téléchargement des tuiles à 125 bandes
models/      meilleurs poids (mini U-Net et 2 ResNet-18)
results/     résultats et historiques d'entraînement
```

Remarque : les journaux d'entraînement des ResNet affichent « ResNet-34 » : c'est un libellé obsolète (corrigé dans le code), l'architecture utilisée est bien `resnet18` (voir `options.json` de chaque run).

## Modèles de la grille de transfer learning

Les 9 modèles de la grille (ImageNet, Sentinel-2, scratch × all / first / last / lora) sont dans la [release v1.0](https://github.com/Samiaarhab/methane-plume-segmentation/releases/tag/v1.0) : `modeles_transfert.zip` (471 Mo), avec `best.pt`, `options.json` et `split.json` pour chaque run. Dans le dépôt, seuls les modèles principaux sont versionnés dans `models/` (3 seeds du mini U-Net, 1300 tuiles, et les 2 ResNet-18 `p125_s2_first` et `p125_in_all`).
