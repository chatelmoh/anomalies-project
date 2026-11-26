"""Utilidades comunes para whole-slide images (WSI) con OpenSlide.

Ideas clave que conviene saber defender:
- Una WSI es una pirámide: el nivel 0 es la resolución máxima (en Camelyon16,
  ~0.23-0.24 µm/píxel, lo que se llama "40x") y cada nivel siguiente está
  submuestreado (x2, x4, ...). Nunca se carga entera en memoria: se leen regiones.
- Todas las coordenadas (teselas, anotaciones) se expresan en píxeles del NIVEL 0.
  Así son independientes del nivel del que leamos.
- La escala física se fija en µm/píxel (MPP), no en "aumentos": 20x es una
  etiqueta nominal y dos escáneres "a 40x" pueden diferir un ~7 % en MPP.
"""
from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import openslide
from PIL import Image

# En los XML de Camelyon16 (formato ASAP) los grupos "_0" y "_1" son tumor y "_2"
# son zonas NO tumorales recortadas dentro de una anotación tumoral (agujeros).
TUMOR_GROUPS = {"_0", "_1", "tumor", "metastases"}
EXCLUSION_GROUPS = {"_2", "exclusion"}


# ---------------------------------------------------------------------------
# Metadatos y lectura
# ---------------------------------------------------------------------------
def get_base_mpp(slide: openslide.OpenSlide, fallback: float | None = None) -> float:
    """µm por píxel del nivel 0. OpenSlide lo saca de las etiquetas de resolución del TIFF."""
    mpp = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if mpp is not None:
        return float(mpp)
    if fallback is not None:
        warnings.warn(f"La lámina no declara MPP; uso el valor de respaldo {fallback} µm/px")
        return fallback
    raise ValueError("La lámina no declara MPP; pasa --base-mpp (≈0.243 en Camelyon16)")


def read_tile(slide: openslide.OpenSlide, x: int, y: int, size0: int, out_px: int) -> Image.Image:
    """Lee un cuadrado de `size0` px de nivel 0 en (x, y) y lo devuelve como `out_px`×`out_px` RGB.

    En vez de leer siempre del nivel 0 (lento: 4x más píxeles a descomprimir),
    elegimos el nivel más pequeño que aún tenga al menos la resolución pedida y
    reescalamos el resto. Ejemplo Camelyon16: queremos 0.5 µm/px, el nivel 0 está
    a 0.243 → factor 2.06 → leemos del nivel 1 (x2) ~231 px y bajamos a 224.
    """
    ds_needed = size0 / out_px
    level = slide.get_best_level_for_downsample(ds_needed)
    level_ds = slide.level_downsamples[level]
    w = math.ceil(size0 / level_ds)
    region = slide.read_region((int(x), int(y)), level, (w, w))  # RGBA; ubicación SIEMPRE en coords nivel 0
    # Fuera de la zona escaneada read_region devuelve píxeles transparentes (0,0,0,0):
    # los componemos sobre blanco para que parezcan fondo de vidrio y no tejido negro.
    rgb = Image.new("RGB", region.size, (255, 255, 255))
    rgb.paste(region, mask=region.getchannel("A"))
    if rgb.size != (out_px, out_px):
        rgb = rgb.resize((out_px, out_px), Image.Resampling.LANCZOS)
    return rgb


# ---------------------------------------------------------------------------
# Máscara de tejido
# ---------------------------------------------------------------------------
@dataclass
class TissueMask:
    thumb: np.ndarray  # miniatura RGB (H, W, 3) uint8
    mask: np.ndarray   # bool (H, W)
    dsx: float         # factor nivel0 → miniatura en x
    dsy: float
    otsu_threshold: float


def tissue_mask(slide: openslide.OpenSlide, base_mpp: float, thumb_ds: float = 32.0,
                min_component_um2: float = 50_000.0, min_saturation: int = 15,
                min_value: int = 30) -> TissueMask:
    """Segmenta tejido vs. fondo con Otsu sobre la SATURACIÓN de una miniatura.

    ¿Por qué saturación y no gris? El fondo de vidrio es blanco (saturación ~0) y el
    tejido teñido con H&E es rosa/morado (saturación alta). En gris, las zonas
    negras (bordes sin escanear, sombras) parecerían tejido; en saturación no.
    Además filtramos píxeles muy oscuros (V bajo), donde la saturación es ruidosa.
    Otsu elige el umbral que maximiza la varianza entre clases del histograma:
    no hay que ajustarlo a mano por lámina, aunque ponemos un mínimo por si la
    lámina es casi todo fondo.
    """
    w0, h0 = slide.dimensions
    thumb_img = slide.get_thumbnail((math.ceil(w0 / thumb_ds), math.ceil(h0 / thumb_ds))).convert("RGB")
    thumb = np.asarray(thumb_img)
    dsx, dsy = w0 / thumb.shape[1], h0 / thumb.shape[0]

    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    thr, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(thr, min_saturation)
    mask = (sat > thr) & (hsv[..., 2] > min_value)

    # Morfología: "open" quita motas sueltas, "close" rellena huecos pequeños del tejido.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m8 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, k)

    # Quitamos componentes conexas diminutas (polvo, restos) con un área mínima en µm².
    px_area_um2 = (dsx * base_mpp) * (dsy * base_mpp)
    min_px = max(1, int(min_component_um2 / px_area_um2))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return TissueMask(thumb=thumb, mask=keep[lab], dsx=dsx, dsy=dsy, otsu_threshold=float(thr))


# ---------------------------------------------------------------------------
# Anotaciones ASAP (XML de Camelyon)
# ---------------------------------------------------------------------------
@dataclass
class Polygon:
    group: str
    points: np.ndarray  # (N, 2) float, coords nivel 0

    @property
    def is_exclusion(self) -> bool:
        return self.group.lower() in EXCLUSION_GROUPS


def parse_asap_xml(path: str | Path) -> list[Polygon]:
    polys = []
    for ann in ET.parse(path).getroot().iter("Annotation"):
        group = (ann.get("PartOfGroup") or "").strip()
        coords = sorted(ann.iter("Coordinate"), key=lambda c: int(c.get("Order", 0)))
        pts = np.array([[float(c.get("X").replace(",", ".")), float(c.get("Y").replace(",", "."))]
                        for c in coords], dtype=np.float64)
        if len(pts) < 3:
            continue
        if group.lower() not in TUMOR_GROUPS | EXCLUSION_GROUPS:
            warnings.warn(f"{Path(path).name}: grupo desconocido '{group}', lo trato como tumor")
        polys.append(Polygon(group, pts))
    return polys


def lesion_area_px(polys: list[Polygon]) -> float:
    """Área tumoral aproximada (px² de nivel 0) con la fórmula del cordón (shoelace)."""
    def area(p):
        x, y = p[:, 0], p[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return sum(-area(p.points) if p.is_exclusion else area(p.points) for p in polys)


def rasterize_annotations(polys: list[Polygon], w0: int, h0: int, ds: float) -> np.ndarray:
    """Máscara uint8 (1 = tumor) a escala nivel0/ds. Primero pinta tumor, luego borra exclusiones."""
    h, w = math.ceil(h0 / ds), math.ceil(w0 / ds)
    mask = np.zeros((h, w), dtype=np.uint8)
    tumor = [np.round(p.points / ds).astype(np.int32) for p in polys if not p.is_exclusion]
    excl = [np.round(p.points / ds).astype(np.int32) for p in polys if p.is_exclusion]
    # Un polígono por llamada: así los solapes entre anotaciones se unen en vez de anularse.
    for p in tumor:
        cv2.fillPoly(mask, [p], 1)
    for p in excl:
        cv2.fillPoly(mask, [p], 0)
    return mask


# ---------------------------------------------------------------------------
# Fracción de una máscara dentro de cada tesela (vectorizado)
# ---------------------------------------------------------------------------
def grid_fraction(mask: np.ndarray, xs0: np.ndarray, ys0: np.ndarray, size0: int,
                  dsx: float, dsy: float) -> np.ndarray:
    """Media de `mask` dentro de cada tesela [x, x+size0) × [y, y+size0) (coords nivel 0).

    Usa una imagen integral: la suma de cualquier rectángulo sale con 4 accesos,
    así evaluamos decenas de miles de teselas sin bucles.
    """
    H, W = mask.shape
    ii = cv2.integral(mask.astype(np.uint8))  # (H+1, W+1)
    x0 = np.clip(np.floor(xs0 / dsx).astype(int), 0, W)
    x1 = np.clip(np.ceil((xs0 + size0) / dsx).astype(int), 0, W)
    y0 = np.clip(np.floor(ys0 / dsy).astype(int), 0, H)
    y1 = np.clip(np.ceil((ys0 + size0) / dsy).astype(int), 0, H)
    s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    return s / np.maximum((x1 - x0) * (y1 - y0), 1)
