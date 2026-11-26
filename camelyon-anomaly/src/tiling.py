"""Paso 3 — Teselado: de una WSI gigante a una tabla de coordenadas de teselas etiquetadas.

No guardamos las teselas como PNG (serían cientos de miles de ficheros y GB de disco):
guardamos solo sus coordenadas de nivel 0 y las leemos al vuelo al extraer características.

Por lámina produce, en <out>/:
  tiles/<slide>.csv    x, y (esquina superior izquierda, nivel 0), tissue_frac, tumor_frac, label
  meta/<slide>.json    MPP, tamaño de tesela en nivel 0, etc. (reproducibilidad)
  qa/<slide>.jpg       miniatura con contorno de tejido (verde) y de tumor (rojo): ¡míralas!
  tiles_summary.csv    recuento por lámina

Etiquetas por tesela: 1 = tumor (≥ --tumor-thr del área anotada), 0 = sin nada de tumor,
-1 = ambigua (borde de lesión). Las ambiguas se excluyen del AUROC pero sirven para el mapa.

Uso:
  python src/tiling.py --data data --out work
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from wsi_utils import (get_base_mpp, grid_fraction, parse_asap_xml,  # noqa: E402
                       rasterize_annotations, tissue_mask)


def tile_slide(slide_path: Path, ann_path: Path | None, args) -> tuple[pd.DataFrame, dict, np.ndarray]:
    slide_id = slide_path.stem
    slide = openslide.OpenSlide(str(slide_path))
    w0, h0 = slide.dimensions
    mpp = get_base_mpp(slide, args.base_mpp)

    # Tamaño de la tesela en píxeles de nivel 0 para que, tras reescalar a 224 px,
    # cada píxel mida --target-mpp µm (0.5 µm/px ≈ "20x", la escala de preentrenamiento
    # de Phikon). Con MPP 0.243 → 461 px; con 0.226 → 496 px. Fijar "el nivel 1" en
    # lugar de la MPP daría escalas físicas distintas por hospital.
    size0 = int(round(args.tile * args.target_mpp / mpp))

    tm = tissue_mask(slide, mpp, thumb_ds=args.thumb_ds)

    # Rejilla regular sin solape (stride = tamaño de tesela).
    xs, ys = np.meshgrid(np.arange(0, w0 - size0 + 1, size0), np.arange(0, h0 - size0 + 1, size0))
    xs, ys = xs.ravel(), ys.ravel()
    tissue = grid_fraction(tm.mask, xs, ys, size0, tm.dsx, tm.dsy)
    keep = tissue >= args.min_tissue
    xs, ys, tissue = xs[keep], ys[keep], tissue[keep]

    tumor_mask = None
    if ann_path is not None and ann_path.exists():
        polys = parse_asap_xml(ann_path)
        tumor_mask = rasterize_annotations(polys, w0, h0, args.label_ds)
        tumor = grid_fraction(tumor_mask, xs, ys, size0, args.label_ds, args.label_ds)
    else:
        tumor = np.zeros_like(tissue)

    label = np.full(len(xs), -1, dtype=np.int8)
    label[tumor >= args.tumor_thr] = 1
    label[tumor <= 1e-6] = 0

    df = pd.DataFrame({"x": xs, "y": ys, "tissue_frac": tissue.round(4),
                       "tumor_frac": tumor.round(4), "label": label})

    # Submuestreo opcional SOLO en láminas normales (para ajustar el modelo de normalidad
    # no hace falta todo; en tumorales queremos todas para el AUROC y el mapa de calor).
    # Semilla derivada del nombre: reproducible e independiente del orden de procesamiento.
    is_normal = slide_id.startswith("normal")
    if is_normal and args.max_tiles_normal and len(df) > args.max_tiles_normal:
        rng = np.random.default_rng(args.seed + zlib.crc32(slide_id.encode()))
        df = df.iloc[np.sort(rng.choice(len(df), args.max_tiles_normal, replace=False))]

    meta = {"slide_id": slide_id, "path": str(slide_path), "width0": w0, "height0": h0,
            "base_mpp": mpp, "target_mpp": args.target_mpp, "tile_px": args.tile, "size0": size0,
            "level_count": slide.level_count, "level_downsamples": list(slide.level_downsamples),
            "thumb_dsx": tm.dsx, "thumb_dsy": tm.dsy, "otsu_threshold": tm.otsu_threshold,
            "has_annotation": tumor_mask is not None, "n_tiles": len(df),
            "n_tumor": int((df.label == 1).sum()), "n_ambiguous": int((df.label == -1).sum())}

    qa = make_qa(tm, tumor_mask, args.label_ds, df, size0)
    slide.close()
    return df, meta, qa


def make_qa(tm, tumor_mask, label_ds, df, size0, max_w=2000) -> np.ndarray:
    img = tm.thumb.copy()
    cnts, _ = cv2.findContours(tm.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, (0, 160, 0), 2)
    if tumor_mask is not None:
        tm_small = cv2.resize(tumor_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(tm_small, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # incluye agujeros "_2"
        cv2.drawContours(img, cnts, -1, (220, 0, 0), 2)
    # Puntos azules = centros de las teselas conservadas (para ver la densidad de la rejilla).
    cx = ((df.x.values + size0 / 2) / tm.dsx).astype(int)
    cy = ((df.y.values + size0 / 2) / tm.dsy).astype(int)
    img[np.clip(cy, 0, img.shape[0] - 1), np.clip(cx, 0, img.shape[1] - 1)] = (0, 0, 255)
    if img.shape[1] > max_w:
        s = max_w / img.shape[1]
        img = cv2.resize(img, (max_w, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"), help="carpeta con slides/ y annotations/")
    ap.add_argument("--out", type=Path, default=Path("work"))
    ap.add_argument("--tile", type=int, default=224)
    ap.add_argument("--target-mpp", type=float, default=0.5)
    ap.add_argument("--min-tissue", type=float, default=0.5, help="fracción mínima de tejido por tesela")
    ap.add_argument("--tumor-thr", type=float, default=0.5, help="fracción mínima de tumor para label=1")
    ap.add_argument("--thumb-ds", type=float, default=32.0)
    ap.add_argument("--label-ds", type=float, default=16.0)
    ap.add_argument("--max-tiles-normal", type=int, default=4000)
    ap.add_argument("--base-mpp", type=float, default=None, help="respaldo si el TIFF no declara MPP")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    for sub in ("tiles", "meta", "qa"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    slides = sorted((args.data / "slides").glob("*.tif"))
    if not slides:
        raise SystemExit(f"No hay .tif en {args.data / 'slides'}")
    for sp in slides:
        sid = sp.stem
        if (args.out / "meta" / f"{sid}.json").exists() and not args.overwrite:
            print(f"✓ {sid} ya teselada")
            continue
        ann = args.data / "annotations" / f"{sid}.xml"
        if sid.startswith("tumor") and not ann.exists():
            print(f"[aviso] {sid} no tiene XML: no se puede etiquetar, la salto")
            continue
        df, meta, qa = tile_slide(sp, ann if ann.exists() else None, args)
        df.to_csv(args.out / "tiles" / f"{sid}.csv", index=False)
        (args.out / "meta" / f"{sid}.json").write_text(json.dumps(meta, indent=2))
        cv2.imwrite(str(args.out / "qa" / f"{sid}.jpg"), cv2.cvtColor(qa, cv2.COLOR_RGB2BGR))
        print(f"{sid}: MPP={meta['base_mpp']:.4f} size0={meta['size0']} teselas={meta['n_tiles']} "
              f"tumor={meta['n_tumor']} ambiguas={meta['n_ambiguous']}")

    metas = [json.loads(p.read_text()) for p in sorted((args.out / "meta").glob("*.json"))]
    cols = ["slide_id", "base_mpp", "size0", "n_tiles", "n_tumor", "n_ambiguous"]
    pd.DataFrame(metas)[cols].to_csv(args.out / "tiles_summary.csv", index=False)


if __name__ == "__main__":
    main()
