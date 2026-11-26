"""Paso 4 — Extracción de características con modelos fundacionales congelados.

Los modelos NO se entrenan: los usamos como "extractores" y cada tesela se convierte
en un vector (embedding). El detector de anomalías del paso 5 trabaja sobre esos vectores.

  dinov2_vits14 : DINOv2 ViT-S/14 (Meta), preentrenado auto-supervisado en ~142 M
                  imágenes NATURALES. 384 dimensiones. Generalista.
  phikon_v2     : Phikon-v2 (Owkin), ViT-L/16 preentrenado con DINOv2 en ~460 M teselas
                  de HISTOLOGÍA a 20x (TCGA, CPTAC y GTEx, este último con tejido sano).
                  1024 dimensiones. Licencia no comercial.

Comparar ambos responde a la pregunta del proyecto: ¿aporta el preentrenamiento en
el dominio (patología) frente a uno generalista? Ojo, también difieren en tamaño
(S vs. L): si queda tiempo, añade dinov2_vitl14 para separar dominio de capacidad.

Salida: <out>/features/<modelo>/<slide>.npz con `features` (N, D) float32 y `x`, `y`
para garantizar que cada vector sigue alineado con su tesela.

Uso (Colab, GPU):
  python src/features.py --work work --model dinov2_vits14
  python src/features.py --work work --model phikon_v2 --batch-size 64
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from wsi_utils import read_tile  # noqa: E402

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class TileDataset(Dataset):
    """Lee teselas de una WSI al vuelo a partir de sus coordenadas.

    El OpenSlide se abre de forma perezosa en __getitem__: cada proceso del DataLoader
    (num_workers > 0) abre su propio manejador, porque compartir uno entre procesos
    tras un fork no es seguro. La lectura/descompresión de la WSI suele ser el cuello
    de botella, más que la GPU: por eso se paraleliza con varios workers.
    """

    def __init__(self, slide_path: str, xs, ys, size0: int, tile_px: int, mean, std):
        self.slide_path, self.xs, self.ys = slide_path, np.asarray(xs), np.asarray(ys)
        self.size0, self.tile_px = size0, tile_px
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self._slide = None

    def __len__(self):
        return len(self.xs)

    def __getitem__(self, i):
        if self._slide is None:
            self._slide = openslide.OpenSlide(self.slide_path)
        img = read_tile(self._slide, self.xs[i], self.ys[i], self.size0, self.tile_px)
        t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (t - self.mean) / self.std


class Encoder(torch.nn.Module):
    """Interfaz común: imagen normalizada (B,3,224,224) → (token CLS, tokens de parche)."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        if name.startswith("dinov2_"):
            self.model = torch.hub.load("facebookresearch/dinov2", name)
            self.mean, self.std = IMAGENET_MEAN, IMAGENET_STD
        elif name == "phikon_v2":
            from transformers import AutoImageProcessor, AutoModel
            proc = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
            # Tomamos media/desviación del propio procesador en vez de suponerlas.
            self.mean, self.std = tuple(proc.image_mean), tuple(proc.image_std)
            self.model = AutoModel.from_pretrained("owkin/phikon-v2")
            self.patch = self.model.config.patch_size
        else:
            raise ValueError(name)
        self.model.eval()

    @torch.inference_mode()
    def forward(self, x):
        if self.name.startswith("dinov2_"):
            out = self.model.forward_features(x)  # ya excluye tokens "register" si los hubiera
            return out["x_norm_clstoken"], out["x_norm_patchtokens"]
        h = self.model(pixel_values=x).last_hidden_state  # (B, 1 + [registros] + parches, D)
        n_patches = (x.shape[-2] // self.patch) * (x.shape[-1] // self.patch)
        return h[:, 0], h[:, -n_patches:]


def pool(cls, patches, mode: str):
    # "cls": resumen global que DINO aprende a llenar de semántica.
    # "cls_mean": concatena además la media de parches (más textura local); doble dimensión.
    if mode == "cls":
        return cls
    return torch.cat([cls, patches.mean(1)], dim=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path("work"), help="salida de tiling.py")
    ap.add_argument("--model", default="dinov2_vits14", choices=["dinov2_vits14", "dinov2_vitl14", "phikon_v2"])
    ap.add_argument("--pool", default="cls", choices=["cls", "cls_mean"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--slides", nargs="*", help="procesar solo estos IDs")
    ap.add_argument("--max-tiles", type=int, default=None, help="para pruebas rápidas")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Encoder(args.model).to(device)
    out_dir = args.work / "features" / f"{args.model}_{args.pool}"
    out_dir.mkdir(parents=True, exist_ok=True)

    metas = sorted((args.work / "meta").glob("*.json"))
    for mp in metas:
        meta = json.loads(mp.read_text())
        sid = meta["slide_id"]
        if args.slides and sid not in args.slides:
            continue
        dst = out_dir / f"{sid}.npz"
        if dst.exists() and not args.overwrite:  # reanudable: Colab corta sesiones
            print(f"✓ {sid} ya extraída")
            continue
        tiles = pd.read_csv(args.work / "tiles" / f"{sid}.csv")
        if args.max_tiles:
            tiles = tiles.head(args.max_tiles)
        ds = TileDataset(meta["path"], tiles.x.values, tiles.y.values, meta["size0"],
                         meta["tile_px"], enc.mean, enc.std)
        dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=device == "cuda", shuffle=False)  # shuffle=False: mantiene el orden

        feats, t0 = [], time.time()
        for batch in dl:
            batch = batch.to(device, non_blocking=True)
            # fp16 en GPU: ~2x más rápido y la mitad de memoria; los embeddings
            # apenas cambian. Guardamos en float32 para Mahalanobis (inversión de covarianza).
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                cls, patches = enc(batch)
                f = pool(cls, patches, args.pool)
            feats.append(f.float().cpu().numpy())
        feats = np.concatenate(feats)
        np.savez(dst, features=feats, x=tiles.x.values, y=tiles.y.values, label=tiles.label.values)
        dt = time.time() - t0
        print(f"{sid}: {feats.shape} en {dt:.0f}s ({len(feats) / dt:.0f} teselas/s)")


if __name__ == "__main__":
    main()
