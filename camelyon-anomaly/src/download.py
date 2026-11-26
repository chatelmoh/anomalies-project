"""Paso 2 — Descarga selectiva de Camelyon16 desde el bucket público de AWS (sin cuenta).

El conjunto completo pesa cientos de GB, así que:
  1. Listamos el bucket (barato: solo metadatos) e indexamos láminas y anotaciones.
  2. Descargamos TODAS las anotaciones XML de tumor (son ficheros pequeños) para
     poder elegir láminas tumorales por área de lesión antes de bajar ninguna imagen.
  3. Elegimos ~10 normales y ~5 tumorales con un tope de tamaño por fichero y
     equilibradas entre los dos hospitales (ver --balance-centres).
  4. Descargamos solo esas .tif, reanudando si ya existen.

Uso:
  python src/download.py --out data --dry-run          # ver qué bajaría y cuánto ocupa
  python src/download.py --out data --n-normal 10 --n-tumor 5 --max-gb 2.5
  python src/download.py --out data --slides normal_001 tumor_078   # elección manual
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import boto3
import pandas as pd
from boto3.s3.transfer import TransferConfig
from botocore import UNSIGNED
from botocore.config import Config

sys.path.insert(0, str(Path(__file__).parent))
from wsi_utils import lesion_area_px, parse_asap_xml  # noqa: E402

BUCKET = "camelyon-dataset"
PREFIX = "CAMELYON16/"
SLIDE_RE = re.compile(r"(?:^|/)((normal|tumor)_(\d{3}))\.tif$", re.IGNORECASE)
XML_RE = re.compile(r"(?:^|/)(tumor_\d{3})\.xml$", re.IGNORECASE)


def s3_client():
    # UNSIGNED = peticiones anónimas: equivale a `aws s3 ... --no-sign-request`.
    return boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))


def list_objects(s3, prefix: str):
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"], obj["Size"]


def centre_hint(slide_id: str) -> str:
    """Hospital de origen según la numeración habitual del entrenamiento de Camelyon16
    (Radboud: normal_001-100 y tumor_001-070; Utrecht: el resto).
    Es una pista: compruébalo con la MPP que guarda el teselado (los escáneres difieren)."""
    kind, num = slide_id.split("_")
    limit = 100 if kind == "normal" else 70
    return "RUMC" if int(num) <= limit else "UMCU"


def index_bucket(s3):
    slides, xml_keys, zip_keys = {}, {}, []
    for key, size in list_objects(s3, PREFIX):
        if m := SLIDE_RE.search(key):
            sid = m.group(1).lower()
            if sid in slides:
                print(f"[aviso] duplicado {sid}: {key} (me quedo con {slides[sid]['key']})")
                continue
            slides[sid] = {"slide_id": sid, "kind": m.group(2).lower(), "key": key, "size": size}
        elif m := XML_RE.search(key):
            xml_keys[m.group(1).lower()] = key
        elif key.lower().endswith(".zip") and "annotation" in key.lower() and "test" not in key.lower():
            zip_keys.append(key)
    return pd.DataFrame(slides.values()), xml_keys, zip_keys


def fetch_annotations(s3, xml_keys: dict, zip_keys: list, ann_dir: Path) -> None:
    ann_dir.mkdir(parents=True, exist_ok=True)
    if xml_keys:
        for sid, key in xml_keys.items():
            dst = ann_dir / f"{sid}.xml"
            if not dst.exists():
                s3.download_file(BUCKET, key, str(dst))
    elif zip_keys:  # algunas copias del dataset solo traen lesion_annotations.zip
        for key in zip_keys:
            buf = io.BytesIO()
            s3.download_fileobj(BUCKET, key, buf)
            with zipfile.ZipFile(buf) as zf:
                for name in zf.namelist():
                    if m := XML_RE.search(name):
                        (ann_dir / f"{m.group(1).lower()}.xml").write_bytes(zf.read(name))
    else:
        raise RuntimeError("No encuentro anotaciones en el bucket; revisa `aws s3 ls --no-sign-request "
                           f"--recursive s3://{BUCKET}/{PREFIX} | grep -i xml`")


def pick(df: pd.DataFrame, n: int, sort_col: str, ascending: bool, balance: bool) -> pd.DataFrame:
    df = df.sort_values(sort_col, ascending=ascending)
    if not balance:
        return df.head(n)
    # Turnamos entre hospitales: si todas las normales vinieran de un centro y los
    # tumores de otro, el detector podría aprender "escáner" en vez de "tumor".
    groups = [g for _, g in df.groupby("centre")]
    out, i = [], 0
    while len(out) < n and any(i < len(g) for g in groups):
        out += [g.iloc[i] for g in groups if i < len(g)]
        i += 1
    return pd.DataFrame(out[:n])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--n-normal", type=int, default=10)
    ap.add_argument("--n-tumor", type=int, default=5)
    ap.add_argument("--max-gb", type=float, default=2.5, help="tope de tamaño por lámina")
    ap.add_argument("--slides", nargs="*", help="lista explícita de IDs (ignora la selección automática)")
    ap.add_argument("--no-balance-centres", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    s3 = s3_client()
    df, xml_keys, zip_keys = index_bucket(s3)
    if df.empty:
        raise RuntimeError(f"No he encontrado .tif bajo s3://{BUCKET}/{PREFIX}")
    print(f"Bucket: {(df.kind == 'normal').sum()} normales, {(df.kind == 'tumor').sum()} tumorales, "
          f"{df['size'].sum() / 1e9:.0f} GB en total")
    df["centre"] = df.slide_id.map(centre_hint)
    df["size_gb"] = df["size"] / 1e9

    ann_dir = args.out / "annotations"
    fetch_annotations(s3, xml_keys, zip_keys, ann_dir)
    areas = {p.stem: lesion_area_px(parse_asap_xml(p)) for p in ann_dir.glob("tumor_*.xml")}
    df["lesion_area_px"] = df.slide_id.map(areas).fillna(0.0)

    if args.slides:
        sel = df[df.slide_id.isin([s.lower() for s in args.slides])]
    else:
        ok = df[df.size_gb <= args.max_gb]
        balance = not args.no_balance_centres
        # Normales: las más pequeñas (menos descarga). Tumorales: las de MÁS área
        # tumoral, para tener suficientes teselas positivas y un AUROC estable.
        # Ojo: es un sesgo de selección (lesiones grandes = caso fácil); dilo en el README.
        normals = pick(ok[ok.kind == "normal"], args.n_normal, "size", True, balance)
        tumors = pick(ok[(ok.kind == "tumor") & (ok.lesion_area_px > 0)], args.n_tumor,
                      "lesion_area_px", False, balance)
        sel = pd.concat([normals, tumors])

    cols = ["slide_id", "kind", "centre", "size_gb", "lesion_area_px", "key", "size"]
    print(sel[cols[:-2]].to_string(index=False))
    print(f"Total a descargar: {sel.size_gb.sum():.1f} GB")
    args.out.mkdir(parents=True, exist_ok=True)
    sel[cols].to_csv(args.out / "manifest.csv", index=False)
    if args.dry_run:
        return

    img_dir = args.out / "slides"
    img_dir.mkdir(parents=True, exist_ok=True)
    tcfg = TransferConfig(multipart_chunksize=64 * 2**20, max_concurrency=8)
    for r in sel.itertuples():
        dst = img_dir / f"{r.slide_id}.tif"
        if dst.exists() and dst.stat().st_size == r.size:
            print(f"✓ {r.slide_id} ya existe")
            continue
        print(f"↓ {r.slide_id} ({r.size_gb:.2f} GB)")
        tmp = dst.with_suffix(".part")  # descarga atómica: nunca queda un .tif a medias
        s3.download_file(BUCKET, r.key, str(tmp), Config=tcfg)
        tmp.rename(dst)


if __name__ == "__main__":
    main()
