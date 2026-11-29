"""Imagen satelital de una zona candidata, para revisarla sin salir del dashboard.

Arma un mosaico con las teselas de Esri World Imagery alrededor de la zona y dibuja encima
los radios de 500 m y 1 km, el centro de la zona y los supermercados de OpenStreetMap
(en el centro de su celda de 250 m). Necesita internet; si no hay, devuelve None.

Uso desde la raíz del repositorio:

    from dashboard.satelital import imagen_zona
    jpg = imagen_zona(lat, lon, supermercados=[(lat1, lon1), ...])
"""
from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageDraw

URL_TESELAS = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ATRIBUCION = "Imagen satelital: Esri, Maxar, Earthstar Geographics y la comunidad de usuarios de SIG"
TESELA = 256


def _a_pixel(lat: float, lon: float, z: int) -> tuple[float, float]:
    """Coordenadas geográficas -> píxel global en Web Mercator al zoom z."""
    n = TESELA * 2 ** z
    x = (lon + 180) / 360 * n
    s = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def metros_por_pixel(lat: float, z: int) -> float:
    return 156543.03392 * math.cos(math.radians(lat)) / 2 ** z


def _tesela(z: int, x: int, y: int, sesion: requests.Session) -> Image.Image | None:
    try:
        r = sesion.get(URL_TESELAS.format(z=z, x=x, y=y), timeout=10)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return None


def imagen_zona(lat: float, lon: float, supermercados: list[tuple[float, float]] | None = None,
                semilado_m: float = 1150, zoom: int = 16, numero: str | None = None) -> bytes | None:
    """JPEG de la zona: cuadrado de 2 × semilado_m metros centrado en (lat, lon)."""
    mpp = metros_por_pixel(lat, zoom)
    cx, cy = _a_pixel(lat, lon, zoom)
    medio = semilado_m / mpp
    x0, y0, x1, y1 = cx - medio, cy - medio, cx + medio, cy + medio
    tx = range(int(x0 // TESELA), int(x1 // TESELA) + 1)
    ty = range(int(y0 // TESELA), int(y1 // TESELA) + 1)
    pares = [(x, y) for y in ty for x in tx]

    with requests.Session() as sesion, ThreadPoolExecutor(max_workers=8) as ex:
        sesion.headers["User-Agent"] = "supermarket-location-analytics (proyecto académico UdeC)"
        teselas = list(ex.map(lambda p: _tesela(zoom, p[0], p[1], sesion), pares))
    if sum(t is not None for t in teselas) < len(teselas) / 2:
        return None  # sin internet o servicio caído

    mosaico = Image.new("RGB", (len(tx) * TESELA, len(ty) * TESELA), (40, 40, 40))
    for (x, y), t in zip(pares, teselas):
        if t is not None:
            mosaico.paste(t, ((x - tx.start) * TESELA, (y - ty.start) * TESELA))
    ox, oy = tx.start * TESELA, ty.start * TESELA
    img = mosaico.crop((round(x0 - ox), round(y0 - oy), round(x1 - ox), round(y1 - oy)))

    # Capa de dibujo semitransparente encima de la imagen
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    c = (img.width / 2, img.height / 2)
    for radio, ancho in [(1000, 4), (500, 4)]:
        r = radio / mpp
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=(255, 255, 255, 235), width=ancho)
    for slat, slon in supermercados or []:
        sx, sy = _a_pixel(slat, slon, zoom)
        px, py = sx - x0, sy - y0
        if 0 <= px <= img.width and 0 <= py <= img.height:
            d.ellipse([px - 12, py - 12, px + 12, py + 12], fill=(255, 196, 0, 255), outline=(20, 20, 20, 255), width=3)
    r = 26
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(255, 255, 255, 255), outline=(20, 20, 20, 255), width=3)
    if numero:
        d.text(c, str(numero), fill=(20, 20, 20, 255), anchor="mm", font_size=30)
    img = Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB")

    salida = io.BytesIO()
    img.save(salida, format="JPEG", quality=85)
    return salida.getvalue()
