# Detección de anomalías en histopatología con modelos fundacionales (Camelyon16)

> Borrador: pasos 2–4 (descarga, teselado, características). Los resultados y la tabla comparativa llegarán con los pasos 5–7.

## Estructura

```
src/
  wsi_utils.py   lectura de WSI, máscara de tejido, anotaciones ASAP, fracciones por tesela
  download.py    paso 2: descarga selectiva desde s3://camelyon-dataset (sin cuenta AWS)
  tiling.py      paso 3: rejilla de teselas a 0.5 µm/px (~20x) + etiquetas + imágenes de control
  features.py    paso 4: embeddings con DINOv2 ViT-S/14 y Phikon-v2
data/            slides/*.tif, annotations/*.xml, manifest.csv
work/            tiles/, meta/, qa/, features/<modelo>_<pool>/
```

## Ejecutar en Google Colab (T4)

```python
!git clone https://github.com/<tu-usuario>/camelyon-anomaly.git
%cd camelyon-anomaly
!pip install -q -r requirements.txt
!df -h /content                       # comprueba el disco libre antes de descargar

!python src/download.py --out data --dry-run          # revisa la selección y los GB
!python src/download.py --out data --n-normal 10 --n-tumor 5 --max-gb 2.5

!python src/tiling.py --data data --out work          # revisa work/qa/*.jpg
!python src/features.py --work work --model dinov2_vits14 --batch-size 128
!python src/features.py --work work --model phikon_v2   --batch-size 64
```

Consejo: deja `data/` en el disco local de Colab (es mucho más rápido) y copia `work/` a Google Drive al terminar; las láminas se pueden volver a descargar, los embeddings cuestan tiempo de GPU. Los scripts son reanudables: si la sesión se corta, vuelve a lanzarlos.

## Decisiones de diseño (resumen)

- **Escala por MPP, no por nivel**: cada tesela cubre 112 × 112 µm (224 px × 0.5 µm/px), sea cual sea el escáner.
- **Máscara de tejido**: Otsu sobre la saturación HSV de una miniatura, con filtrado morfológico y por área.
- **Etiquetas**: 1 si ≥ 50 % de la tesela es tumor anotado, 0 si no tiene nada de tumor, −1 (ambigua) en bordes de lesión.
- **Sin PNG intermedios**: se guardan coordenadas; las teselas se leen al vuelo con OpenSlide.
- **Selección de láminas**: equilibrada entre hospitales (Radboud/Utrecht) para no confundir tumor con escáner; tumorales con mayor área de lesión (sesgo hacia casos fáciles, documentado).

## Licencias

Camelyon16: CC0. Phikon-v2: licencia no comercial de Owkin (uso de investigación). DINOv2: Apache 2.0.
