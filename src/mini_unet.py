"""Premiere approche : un mini U-Net ecrit a la main.

Entree  : un lot de tuiles, de forme (N, 125, 512, 512)
Sortie  : un score par pixel, de forme (N, 1, 512, 512)
          (score > 0  <=>  probabilite de methane > 0.5 apres la sigmoide)

Le reseau a trois parties :
  1. la DESCENTE (encodeur) : convolutions + pooling, l'image retrecit
     et le nombre de cartes augmente ; le reseau comprend CE QU'il y a ;
  2. le FOND : la vue la plus resumee de la tuile ;
  3. la REMONTEE (decodeur) : on regrandit l'image et on recolle les cartes
     gardees pendant la descente, pour retrouver OU sont les choses.

Lancer ce fichier seul affiche la forme du tableau a chaque etage :
    python mini_unet.py
"""
import torch
import torch.nn as nn


# La brique de base : deux convolutions 3x3, chacune suivie d'un ReLU.
# Avec batchnorm=True, on ajoute entre les deux une normalisation des cartes :
# elle ramene leurs valeurs a une echelle stable, ce qui aide l'apprentissage
# a demarrer et a ne pas rester bloque.
# Entree : nombre de cartes qui entrent, nombre qui sortent, batchnorm oui/non
# Sortie : le bloc, pret a etre applique a un tableau (N, cin, H, W)
def double_conv(cin, cout, batchnorm=False):
    layers = []
    for c_in in (cin, cout):
        # padding=1 borde l'image de zeros : la taille H x W ne change pas
        layers.append(nn.Conv2d(c_in, cout, kernel_size=3, padding=1))
        if batchnorm:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class MiniUNet(nn.Module):
    """U-Net a 4 etages, 32 filtres au premier, doubles a chaque descente."""

    # Entree : nombre de bandes (125), filtres du 1er etage, batchnorm oui/non,
    #          prior = part de pixels de methane attendue (ex. 0.01) ou None,
    #          dropout = part des cartes du fond eteintes au hasard a l'entrainement
    # Sortie : le reseau
    def __init__(self, n_bands=125, base=32, batchnorm=False, prior=None, dropout=0.0):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16

        # --- DESCENTE : 4 etages -------------------------------------------
        self.down1 = double_conv(n_bands, c1, batchnorm)   # 125 -> 32 cartes
        self.down2 = double_conv(c1, c2, batchnorm)        # 32  -> 64
        self.down3 = double_conv(c2, c3, batchnorm)        # 64  -> 128
        self.down4 = double_conv(c3, c4, batchnorm)        # 128 -> 256
        self.pool = nn.MaxPool2d(2)             # divise H et W par 2, aucun poids

        # --- FOND -----------------------------------------------------------
        self.bottom = double_conv(c4, c5, batchnorm)       # 256 -> 512
        # Dropout2d eteint des cartes entieres au hasard pendant l'entrainement :
        # le reseau ne peut pas s'appuyer sur un seul detecteur, il apprend moins
        # par coeur. Place au fond, la ou il y a le plus de parametres.
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        # --- REMONTEE : 4 etages --------------------------------------------
        # ConvTranspose2d double H et W (c'est l'inverse du pooling, mais appris).
        # Apres l'agrandissement on colle les cartes de la descente (cat), donc
        # le bloc qui suit recoit 2 fois plus de cartes : c + c.
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = double_conv(c4 + c4, c4, batchnorm)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = double_conv(c3 + c3, c3, batchnorm)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = double_conv(c2 + c2, c2, batchnorm)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = double_conv(c1 + c1, c1, batchnorm)

        # --- SORTIE : une convolution 1x1 qui resume 32 cartes en 1 score ----
        self.head = nn.Conv2d(c1, 1, kernel_size=1)
        # Depart de la derniere couche : sans reglage, le reseau commence en
        # annoncant 50 % de methane partout, puis s'ecrase vers "rien". Avec
        # prior=0.01, il commence en annoncant 1 %, proche de la realite.
        if prior is not None:
            nn.init.constant_(self.head.bias, float(torch.log(torch.tensor(prior / (1 - prior)))))

    # Fait passer un lot de tuiles dans le reseau.
    # Entree : x de forme (N, 125, 512, 512) ; verbose=True affiche les formes
    # Sortie : scores de forme (N, 1, 512, 512)
    def forward(self, x, verbose=False):
        def show(nom, t):
            if verbose:
                print(f"{nom:<28} {tuple(t.shape)}")

        show("entree", x)

        # DESCENTE : a chaque etage on garde une copie (s1..s4) avant le pooling
        s1 = self.down1(x);              show("descente 1 (copie s1)", s1)
        s2 = self.down2(self.pool(s1));  show("descente 2 (copie s2)", s2)
        s3 = self.down3(self.pool(s2));  show("descente 3 (copie s3)", s3)
        s4 = self.down4(self.pool(s3));  show("descente 4 (copie s4)", s4)

        # FOND
        b = self.drop(self.bottom(self.pool(s4)));  show("fond", b)

        # REMONTEE : agrandir, coller la copie de meme taille, deux convolutions
        u = self.up4(b)
        u = self.dec4(torch.cat([u, s4], dim=1));  show("remontee 4", u)
        u = self.up3(u)
        u = self.dec3(torch.cat([u, s3], dim=1));  show("remontee 3", u)
        u = self.up2(u)
        u = self.dec2(torch.cat([u, s2], dim=1));  show("remontee 2", u)
        u = self.up1(u)
        u = self.dec1(torch.cat([u, s1], dim=1));  show("remontee 1", u)

        out = self.head(u);              show("sortie (scores)", out)
        return out


# Compte les parametres appris du reseau, etage par etage.
# Entree : le reseau
# Sortie : nombre total de parametres
def count_parameters(model):
    total = 0
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        if n:
            print(f"{name:<8} {n:>10,}".replace(",", " "))
        total += n
    print(f"{'TOTAL':<8} {total:>10,}".replace(",", " "))
    return total


# Petit test : une fausse tuile traverse le reseau et on verifie les formes.
if __name__ == "__main__":
    model = MiniUNet(n_bands=125, base=32)
    x = torch.randn(1, 125, 512, 512)        # 1 tuile au hasard, juste pour tester
    with torch.no_grad():
        y = model(x, verbose=True)
    assert y.shape == (1, 1, 512, 512), "la sortie doit avoir la taille de la tuile"

    print("\nParametres par partie :")
    count_parameters(model)

    proba = torch.sigmoid(y)                 # scores -> probabilites entre 0 et 1
    print("\nprobabilites entre", round(proba.min().item(), 3),
          "et", round(proba.max().item(), 3),
          "(proches de 0.5 : le reseau n'a encore rien appris)")