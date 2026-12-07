"""Transfer learning : un U-Net dont la descente est un ResNet pre-entraine (ResNet-18 ou ResNet-34, option --arch).

Le reseau a la meme forme que le mini U-Net, mais sa moitie descendante (l'encodeur)
est un ResNet deja entraine (ImageNet ou Sentinel-2). La moitie qui remonte (le decodeur)
est neuve et toujours entrainee.

Les strategies comparees ne different que par ce qu'on laisse apprendre dans
l'encodeur :
  all      tout l'encodeur est ajuste (fine-tuning complet)
  frozen   rien n'est ajuste
  first    seul le debut de l'encodeur est ajuste (layer1)
  last     seule la fin de l'encodeur est ajustee (layer4)
  lora     l'encodeur est gele, on ajoute de petites corrections apprises
  scratch  meme reseau, sans les poids d'ImageNet (le temoin)

Dans tous les cas, la toute premiere convolution est entrainee : elle a ete
adaptee de 3 a 16 canaux, donc elle n'est plus vraiment celle d'ImageNet.
"""
import torch
import torch.nn as nn

STRATEGIES = ["all", "frozen", "first", "last", "lora", "scratch"]

# Poids ResNet-18 pre-entraines sur Sentinel-2 (SSL4EO-S12, MoCo, 13 canaux, sans etiquette)
S2_REPO = "torchgeo/resnet18_sentinel2_all_moco"
S2_FILE = "resnet18_sentinel2_all_moco.pth"
# longueurs d'onde (nm) des 13 bandes Sentinel-2, dans l'ordre du fichier de poids
S2_WL = [443, 490, 560, 665, 705, 740, 783, 842, 865, 940, 1375, 1610, 2190]


# Charge l'encodeur Sentinel-2 et construit une 1re convolution a n_bands canaux :
# chaque bande recoit le filtre de la bande Sentinel-2 la plus proche en longueur d'onde.
# Entree : l'encodeur smp (resnet18), les longueurs d'onde des bandes
# Sortie : rien (l'encodeur est modifie sur place)
def load_sentinel2(encoder, band_wl, n_extra=0):
    from huggingface_hub import hf_hub_download
    sd = torch.load(hf_hub_download(S2_REPO, S2_FILE), map_location="cpu", weights_only=True)
    w13 = sd.pop("conv1.weight")                                   # (64, 13, 7, 7)
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    enc_keys = set(encoder.state_dict())
    kept = sum(k in enc_keys for k in sd)
    assert kept >= 0.5 * len(sd), f"seulement {kept}/{len(sd)} tenseurs repris : noms incompatibles"
    encoder.load_state_dict({k: v for k, v in sd.items() if k in enc_keys}, strict=False)
    idx = [min(range(13), key=lambda j: abs(S2_WL[j] - wl)) for wl in band_wl]
    print("poids Sentinel-2 :", kept, "tenseurs repris | correspondance des bandes :",
          "  ".join(f"{int(wl)}->{S2_WL[j]}" for wl, j in zip(band_wl, idx)))
    conv = encoder.conv1
    n_bands = len(band_wl) + n_extra
    new = nn.Conv2d(n_bands, conv.out_channels, conv.kernel_size, stride=conv.stride,
                    padding=conv.padding, bias=False)
    w = w13[:, idx]
    if n_extra:                       # canaux en plus (mag1c) : filtre moyen
        w = torch.cat([w, w13.mean(1, keepdim=True).repeat(1, n_extra, 1, 1)], 1)
    new.weight.data = w.clone() * (13.0 / n_bands)
    encoder.conv1 = new


# Adapte la premiere convolution d'ImageNet (3 canaux) a n_bands canaux : chaque
# nouveau canal recoit la moyenne des 3 filtres d'origine, multipliee par 3/n
# pour que la sortie garde le meme ordre de grandeur qu'avec une image RGB.
# Entree : la convolution d'origine, le nombre de bandes voulu
# Sortie : une nouvelle convolution a n_bands canaux
def inflate_first_conv(conv, n_bands):
    w = conv.weight.data                                   # (64, 3, 7, 7)
    new_w = w.mean(dim=1, keepdim=True).repeat(1, n_bands, 1, 1) * (3.0 / n_bands)
    new = nn.Conv2d(n_bands, conv.out_channels, conv.kernel_size, stride=conv.stride,
                    padding=conv.padding, bias=conv.bias is not None)
    new.weight.data = new_w
    return new


class LoRAConv(nn.Module):
    """Une convolution gelee + une petite correction apprise (LoRA).

    sortie = conv_gelee(x) + B(A(x)) * echelle
    A reduit a `rank` cartes, B revient au nombre de cartes d'origine. B part de
    zero : au depart la correction est nulle et le reseau se comporte exactement
    comme le modele pre-entraine.
    """

    # Entree : la convolution d'origine, le rang de la correction
    # Sortie : un module qui la remplace
    def __init__(self, conv, rank=8):
        super().__init__()
        self.conv = conv
        for p in self.conv.parameters():
            p.requires_grad = False
        self.A = nn.Conv2d(conv.in_channels, rank, conv.kernel_size, stride=conv.stride,
                           padding=conv.padding, bias=False)
        self.B = nn.Conv2d(rank, conv.out_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.B.weight)
        self.scale = 1.0

    def forward(self, x):
        return self.conv(x) + self.B(self.A(x)) * self.scale


# Remplace chaque convolution 3x3 d'un bloc par sa version LoRA.
# Entree : un module (par exemple encoder.layer1), le rang
# Sortie : nombre de convolutions remplacees
def add_lora(module, rank):
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and child.kernel_size == (3, 3):
            setattr(module, name, LoRAConv(child, rank))
            n += 1
        else:
            n += add_lora(child, rank)
    return n


class TransferUNet(nn.Module):
    """U-Net a encodeur ResNet (resnet18 ou resnet34), avec une strategie d'adaptation au choix."""

    # Entree : nombre de canaux, strategie, probabilite de depart, rang LoRA,
    #          weights (nom des poids pre-entraines, None pour aucun)
    #          arch (resnet34 ou resnet18), band_wl (longueurs d'onde, pour sentinel2)
    # Sortie : le reseau ; sa sortie est (N, 1, H, W) de scores
    def __init__(self, n_bands, strategy="all", prior=0.01, lora_rank=8, weights="imagenet",
                 arch="resnet34", band_wl=None):
        super().__init__()
        import segmentation_models_pytorch as smp
        assert strategy in STRATEGIES
        self.strategy = strategy
        if strategy == "scratch":
            weights = None
        if weights == "sentinel2":
            assert arch == "resnet18" and band_wl is not None, "sentinel2 : resnet18 + band_wl"
        if strategy == "scratch":
            # temoin : aucun poids d'ImageNet, la 1re couche est creee a n_bands canaux
            self.net = smp.Unet(arch, encoder_weights=None, in_channels=n_bands, classes=1)
        elif weights == "sentinel2":
            self.net = smp.Unet(arch, encoder_weights=None, in_channels=n_bands, classes=1)
            load_sentinel2(self.net.encoder, band_wl, n_bands - len(band_wl))
        else:
            self.net = smp.Unet(arch, encoder_weights=weights, in_channels=3, classes=1)
            if n_bands != 3:
                self.net.encoder.conv1 = inflate_first_conv(self.net.encoder.conv1, n_bands)
        enc = self.net.encoder
        if prior is not None:
            head = self.net.segmentation_head[0]
            nn.init.constant_(head.bias, float(torch.log(torch.tensor(prior / (1 - prior)))))

        # --- quelles parties de l'encodeur apprennent ? ---
        stages = [enc.layer1, enc.layer2, enc.layer3, enc.layer4]
        tuned = {"all": stages, "scratch": stages, "frozen": [], "lora": [],
                 "first": [enc.layer1], "last": [enc.layer4]}[strategy]
        self.frozen_parts = [s for s in stages if all(s is not t for t in tuned)]
        for s in self.frozen_parts:
            for p in s.parameters():
                p.requires_grad = False
        if strategy == "lora":
            for s in stages:
                add_lora(s, lora_rank)

    def forward(self, x):
        return self.net(x)

    # Les parties gelees restent en mode evaluation : leurs statistiques de batch
    # normalization, apprises sur ImageNet, ne doivent pas bouger.
    def train(self, mode=True):
        super().train(mode)
        for s in self.frozen_parts:
            s.eval()
        return self

    # Separe les parametres en deux groupes pour l'optimiseur.
    # Entree : aucune
    # Sortie : (parametres neufs, parametres pre-entraines qu'on ajuste)
    def param_groups(self):
        enc = self.net.encoder
        pretrained_ids = set()
        if self.strategy != "scratch":
            for s in (enc.layer1, enc.layer2, enc.layer3, enc.layer4, enc.bn1):
                for name, p in s.named_parameters():
                    if p.requires_grad and ".A." not in name and ".B." not in name:
                        pretrained_ids.add(id(p))
        new, old = [], []
        for p in self.parameters():
            if p.requires_grad:
                (old if id(p) in pretrained_ids else new).append(p)
        return new, old

    # Compte les parametres de l'encodeur et ceux qui sont entraines.
    # Entree : aucune
    # Sortie : dictionnaire de compteurs
    def count(self):
        enc = self.net.encoder
        e_all = sum(p.numel() for p in enc.parameters())
        e_tr = sum(p.numel() for p in enc.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in self.parameters())
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": tot, "trainable": tr, "encoder": e_all, "encoder_trainable": e_tr}


if __name__ == "__main__":
    x = torch.randn(2, 16, 128, 128)
    for s in STRATEGIES:
        m = TransferUNet(16, s, weights=None)
        m.train()
        y = m(x)
        c = m.count()
        new, old = m.param_groups()
        print(f"{s:<8} sortie {tuple(y.shape)} | entraines {c['trainable']:>10,} / {c['total']:,}"
              f" | encodeur ajuste {100 * c['encoder_trainable'] / c['encoder']:5.1f} %"
              f" | groupes {len(new)}/{len(old)}".replace(",", " "))