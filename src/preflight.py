"""Controle avant lancement : bibliotheques, machine, et un essai reel de chaque reseau.

Il repond a quatre questions :
  1. toutes les bibliotheques sont-elles installees, et le GPU est-il visible ?
  2. combien de coeurs, de memoire vive et de memoire GPU sont disponibles ?
  3. chaque reseau tourne-t-il sur de vraies tuiles, et combien de memoire prend-il ?
  4. a quelle vitesse les tuiles sont-elles lues sur le disque ?
Il en deduit combien d'entrainements lancer en parallele et avec combien de workers.

Lancement :
    CUDA_VISIBLE_DEVICES=1 python preflight.py
"""
import importlib, os, sys, time
from pathlib import Path

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/train"
BATCH = 8


# Verifie qu'une bibliotheque s'importe et affiche sa version.
# Entree : nom du module
# Sortie : True si elle est disponible
def check_module(name):
    try:
        m = importlib.import_module(name)
        print(f"  ok   {name:<32} {getattr(m, '__version__', '')}")
        return True
    except Exception as e:
        print(f"  MANQUE {name:<30} ({type(e).__name__})")
        return False


# Fait quelques pas d'entrainement reels et mesure memoire et vitesse.
# Entree : nom, fonction qui construit le reseau, lot d'entree, lot de masques
# Sortie : (memoire GPU maximale en Go, secondes par pas)
def try_model(name, make, x, y, device):
    import torch
    from train_seg import bce_dice_loss
    try:
        model = make().to(device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        times = []
        for step in range(4):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                out = model(x)
            loss = bce_dice_loss(out.float(), y, 10.0)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)
        mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
        sec = sum(times[1:]) / len(times[1:])          # le 1er pas sert d'echauffement
        print(f"  ok   {name:<22} sortie {tuple(out.shape)} | {mem:5.1f} Go | {sec:.2f} s par pas")
        del model, opt
        if device == "cuda":
            torch.cuda.empty_cache()
        return mem, sec
    except Exception as e:
        print(f"  ECHEC {name:<21} {type(e).__name__}: {str(e)[:110]}")
        return None, None


if __name__ == "__main__":
    print("1. Bibliotheques")
    ok = all([check_module(m) for m in
              ["numpy", "torch", "segmentation_models_pytorch", "pandas", "rasterio"]])
    for m in ["mini_unet", "transfer", "train_seg"]:
        ok = check_module(m) and ok
    if not ok:
        raise SystemExit("\n-> il manque quelque chose : corrige avant de lancer")

    import numpy as np, torch
    from torch.utils.data import DataLoader
    from mini_unet import MiniUNet
    from transfer import TransferUNet
    from train_seg import Tiles, channel_stats, list_tiles

    print("\n2. Machine")
    cores = len(os.sched_getaffinity(0))
    # Dans un conteneur (serveur de calcul), os.sched_getaffinity voit TOUS les coeurs de la
    # machine hote (256, par exemple) alors que le conteneur n'a droit qu'a un quota
    # (18, par exemple). On lit le quota reel dans les limites du conteneur.
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            cores = min(cores, max(1, int(int(quota) / int(period))))
    except Exception:
        pass
    load = os.getloadavg()[0]
    mem = {l.split(":")[0]: int(l.split()[1]) / 1e6 for l in open("/proc/meminfo") if ":" in l}
    try:                                              # meme chose pour la memoire vive
        lim = open("/sys/fs/cgroup/memory.max").read().strip()
        if lim != "max":
            mem["MemTotal"] = min(mem["MemTotal"], int(lim) / 1e9)
            mem["MemAvailable"] = min(mem["MemAvailable"], mem["MemTotal"])
    except Exception:
        pass
    print(f"  coeurs utilisables : {cores} | charge actuelle : {load:.1f} (coeurs deja occupes)")
    print(f"  memoire vive : {mem['MemAvailable']:.0f} Go libres sur {mem['MemTotal']:.0f} Go")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    free_gpu = 0.0
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        free_gpu = free / 1e9
        print(f"  GPU : {torch.cuda.get_device_name(0)} | {free_gpu:.0f} Go libres sur {total / 1e9:.0f} Go")
    else:
        print("  ATTENTION : aucun GPU visible, l'entrainement sera tres lent")

    print("\n3. Donnees")
    files = list_tiles(DATA)
    if len(files) < BATCH:
        raise SystemExit(f"  seulement {len(files)} tuiles dans {DATA}")
    d = np.load(files[0])
    print(f"  {len(files)} tuiles | cube {d['cube'].shape} {d['cube'].dtype} | "
          f"masque {d['mask'].shape} | bandes {list(map(int, d['wl']))}")
    shapes = {np.load(f)["cube"].shape for f in files[::max(1, len(files) // 40)]}
    print("  formes rencontrees :", shapes, "-> OK" if len(shapes) == 1 else "-> PROBLEME : tailles differentes")
    mean, std = channel_stats(files, "bands", max_tiles=16)
    ds = Tiles(files, "bands", mean, std, augment=True)

    print("\n4. Vitesse de lecture des tuiles")
    best_w, best_rate = 0, 0.0
    for w in [2, 4, 8, 12]:
        if w > cores:
            break
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=w)
        t0, n = time.time(), 0
        for i, (xb, yb) in enumerate(dl):
            n += xb.size(0)
            if i == 9:
                break
        rate = n / (time.time() - t0)
        print(f"  {w:2d} workers : {rate:5.1f} tuiles par seconde")
        if rate > best_rate * 1.1:
            best_w, best_rate = w, rate
    x, y = xb[:BATCH].to(device), yb[:BATCH].to(device)

    print(f"\n5. Essai reel de chaque reseau (lot de {BATCH} tuiles 512 x 512)")
    n_ch = x.shape[1]
    res = {
        "mini U-Net (base 32)": try_model("mini U-Net base 32", lambda: MiniUNet(n_ch, 32, True, 0.01), x, y, device),
        "resnet tout ajuste": try_model("resnet all", lambda: TransferUNet(n_ch, "all"), x, y, device),
        "resnet gele": try_model("resnet frozen", lambda: TransferUNet(n_ch, "frozen"), x, y, device),
        "resnet lora": try_model("resnet lora", lambda: TransferUNet(n_ch, "lora"), x, y, device),
    }
    mems = [m for m, _ in res.values() if m is not None]
    secs = [s for _, s in res.values() if s is not None]
    if len(mems) < len(res):
        raise SystemExit("\n-> un reseau a echoue : envoie cette sortie avant de lancer")

    print("\n6. Recommandation")
    steps = (len(files) * 0.8) / BATCH
    par_gpu = int(free_gpu * 0.85 // (max(mems) * 1.25)) if device == "cuda" and max(mems) > 0 else 1
    free_cores = max(1, int(cores - load))
    par = max(1, min(par_gpu, 6, free_cores // 3))
    workers = max(2, min(best_w, free_cores // par - 1))
    gpu_time = max(secs) * steps
    io_time = (len(files) * 0.8) / max(best_rate * workers / max(best_w, 1), 1e-6)
    epoch = max(gpu_time * par * 0.6, io_time, gpu_time)
    print(f"  le plus gourmand prend {max(mems):.1f} Go : {par_gpu} entrainements tiendraient sur le GPU")
    print(f"  coeurs libres : {free_cores} -> {par} entrainements en parallele, {workers} workers chacun")
    print(f"  duree estimee : environ {epoch:.0f} s par epoque, soit {epoch * 40 / 60:.0f} min pour 40 epoques par vague")
    print(f"\n  A LANCER :  PAR={par} WORKERS={workers}")
