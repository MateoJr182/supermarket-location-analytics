"""Dashboard: ¿Dónde abrir el próximo supermercado?

Herramienta para equipos de expansión de cadenas de supermercados. Muestra, para el
Gran Santiago y el Gran Concepción, cuántos supermercados faltan en 1 km a la redonda
de cada celda de 250 m respecto de lo que el modelo espera, y un ranking de zonas
candidatas que se recalcula al mover las reglas de decisión.

Se abre desde la raíz del repositorio con:

    streamlit run dashboard/app.py

Lee solo archivos ya versionados (data/processed, resultados/modelo y config.yaml) y usa
`src.modelo.elegir_candidatas`, la misma regla del README, para recalcular las zonas.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import altair as alt
import geopandas as gpd
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import yaml
from shapely.geometry import box

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:  # para importar src/ desde dashboard/
    sys.path.insert(0, str(RAIZ))

from dashboard.satelital import ATRIBUCION, imagen_zona  # noqa: E402
from src.modelo import elegir_candidatas  # noqa: E402

PROC = RAIZ / "data" / "processed"
MODELO = RAIZ / "resultados" / "modelo"

CIUDADES = {"stgo": "Gran Santiago", "ccp": "Gran Concepción"}
LADO_CELDA = 250
TOPE_ESCALA = 3  # la escala de faltantes se recorta en ±3 (cubre el 98% de las celdas)

# Colores. Faltantes: escala divergente con gris en 0. Puntaje y población: un solo tono.
CALIDO = np.array([190, 75, 48])     # faltan supermercados (terracota)
FRIO = np.array([47, 98, 140])       # hay más de los esperados (azul acero)
NEUTRO = np.array([231, 229, 223])   # cerca de lo esperado
SEC_CLARO = np.array([238, 241, 245])
SEC_OSCURO = np.array([22, 45, 79])  # azul marino
TINTA = [28, 28, 26]
ACENTO = "#162d4f"
GRIS = "#6b6a66"
LINEA = "#e3e1db"

st.set_page_config(page_title="Localización de supermercados", layout="wide")

# Streamlit 1.65 es la última versión para Python 3.10; las anteriores a 1.52 no aceptan width="stretch" en los gráficos
VERSION_MINIMA = (1, 65)
if tuple(int(x) for x in st.__version__.split(".")[:2]) < VERSION_MINIMA:
    st.error(f"Este dashboard necesita Streamlit {VERSION_MINIMA[0]}.{VERSION_MINIMA[1]} o superior y está instalada "
             f"la {st.__version__}. Actualízala con:\n\n"
             '`python -m pip install --upgrade "streamlit>=1.65"`')
    st.stop()

st.markdown(f"""
<style>
  .block-container {{padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1400px;}}
  header[data-testid="stHeader"] {{background: transparent;}}
  [data-testid="stDecoration"] {{display: none;}}
  h1, h2, h3, h4 {{letter-spacing: -0.01em;}}
  .sobretitulo {{font-size: 0.75rem; letter-spacing: 0.12em; text-transform: uppercase; color: {GRIS};
                 margin-bottom: 0.3rem;}}
  .bajada {{font-size: 1.02rem; color: #3a3936; max-width: 60rem; line-height: 1.55; margin-bottom: 1.4rem;}}
  .kpis {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.5rem; margin: 0.4rem 0 0.4rem 0;}}
  .kpi {{border-top: 2px solid {ACENTO}; padding-top: 0.6rem;}}
  .kpi .etq {{font-size: 0.78rem; letter-spacing: 0.06em; text-transform: uppercase; color: {GRIS};}}
  .kpi .val {{font-size: 1.9rem; font-weight: 500; color: #1c1c1a; line-height: 1.25; margin-top: 0.15rem;
              font-variant-numeric: tabular-nums;}}
  .kpi .sub {{font-size: 0.8rem; color: {GRIS};}}
  .seccion {{font-size: 0.75rem; letter-spacing: 0.1em; text-transform: uppercase; color: {GRIS};
             border-bottom: 1px solid {LINEA}; padding-bottom: 0.35rem; margin: 1.2rem 0 0.8rem 0;}}
  .nota {{font-size: 0.82rem; color: {GRIS};}}
  .destacado {{border-left: 3px solid {ACENTO}; padding: 0.2rem 0 0.2rem 0.9rem; margin: 1rem 0;
               font-size: 1.02rem;}}
  [data-baseweb="tab"] {{font-size: 0.95rem;}}
  section[data-testid="stSidebar"] h2 {{font-size: 1.15rem;}}
</style>
""", unsafe_allow_html=True)


def seccion(texto: str) -> None:
    st.markdown(f'<div class="seccion">{texto}</div>', unsafe_allow_html=True)


def tarjetas(items: list[tuple[str, str, str]]) -> None:
    """Fila de indicadores: (etiqueta, valor, texto de apoyo)."""
    html = "".join(f'<div class="kpi"><div class="etq">{e}</div><div class="val">{v}</div>'
                   f'<div class="sub">{s_}</div></div>' for e, v, s_ in items)
    st.markdown(f'<div class="kpis" style="grid-template-columns: repeat({len(items)}, 1fr)">{html}</div>',
                unsafe_allow_html=True)


def nota(texto: str) -> None:
    st.markdown(f'<div class="nota">{texto}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Formato en español
# ---------------------------------------------------------------------------

def num(v: float, dec: int = 0) -> str:
    """1234.5 -> '1.234,5'."""
    if pd.isna(v):
        return "—"
    s = f"{v:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def dist_aprox(v: float, unidad: str = " m") -> str:
    """Distancia entre centros de celda, redondeada a 50 m: 559 -> '≈ 550 m'."""
    if pd.isna(v):
        return "—"
    return f"≈ {num(round(v / 50) * 50)}{unidad}"


MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]


def fecha_larga(iso: str) -> str:
    """'2026-10-02' -> '2 de octubre de 2026'."""
    a, m, d = (int(x) for x in str(iso).split("-"))
    return f"{d} de {MESES[m - 1]} de {a}"


MINUSCULAS = {"de", "del", "la", "las", "los", "el", "y"}


def titulo_comuna(nombre: str) -> str:
    """'SAN PEDRO DE LA PAZ' -> 'San Pedro de la Paz'."""
    palabras = str(nombre).lower().split()
    return " ".join(p if (i and p in MINUSCULAS) else p.capitalize() for i, p in enumerate(palabras))


def mezclar(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a[None, :] + (b - a)[None, :] * t[:, None]).round().astype(int)


def colores_faltantes(v: pd.Series) -> np.ndarray:
    t = np.clip(v.to_numpy() / TOPE_ESCALA, -1, 1)
    rgb = np.where((t >= 0)[:, None], mezclar(np.abs(t), NEUTRO, CALIDO), mezclar(np.abs(t), NEUTRO, FRIO))
    return rgb


def colores_secuenciales(v: pd.Series, lo: float, hi: float) -> np.ndarray:
    t = np.clip((v.to_numpy() - lo) / (hi - lo), 0, 1)
    return mezclar(t, SEC_CLARO, SEC_OSCURO)


def gradiente_css(colores: list[np.ndarray]) -> str:
    paradas = ", ".join(f"rgb({c[0]},{c[1]},{c[2]}) {100 * i / (len(colores) - 1):.0f}%" for i, c in enumerate(colores))
    return f"linear-gradient(to right, {paradas})"


def leyenda(titulo: str, colores: list[np.ndarray], etiquetas: list[str], nota: str = "") -> None:
    marcas = "".join(f"<span>{e}</span>" for e in etiquetas)
    st.markdown(
        f"""
        <div style="font-size:0.82rem;max-width:520px;margin:0.2rem 0 0.6rem 0">
          <div style="font-weight:500;margin-bottom:5px">{titulo}</div>
          <div style="height:10px;border-radius:2px;background:{gradiente_css(colores)}"></div>
          <div style="display:flex;justify-content:space-between;color:#52514e;margin-top:2px">{marcas}</div>
          <div style="color:#52514e;margin-top:6px">
            <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#1c1c1a;margin-right:4px"></span>supermercado existente
            <span style="display:inline-block;width:14px;height:14px;border-radius:50%;background:#fff;border:2px solid #1c1c1a;margin:0 4px 0 14px;vertical-align:middle;font-size:9px;line-height:10px;text-align:center">1</span>zona candidata (posición en el ranking)
            {f'<br>{nota}' if nota else ''}
          </div>
        </div>""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Datos (se cargan una sola vez)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Cargando datos…")
def cargar_config() -> dict:
    with open(RAIZ / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner="Preparando las celdas del mapa…")
def cargar_predicciones() -> pd.DataFrame:
    t = pd.read_parquet(PROC / "predicciones_250m.parquet")
    t["comuna_t"] = t["comuna"].map(titulo_comuna)

    # Cuadrados de 250 m en el CRS UTM de cada ciudad, pasados a lat/lon una sola vez
    h = LADO_CELDA / 2
    poligonos = pd.Series(index=t.index, dtype=object)
    for crs, idx in t.groupby("crs_utm").groups.items():
        sub = t.loc[idx]
        geo = gpd.GeoSeries([box(x - h, y - h, x + h, y + h) for x, y in zip(sub.x, sub.y)], index=idx, crs=crs)
        geo = geo.to_crs(4326)
        poligonos.loc[idx] = [np.round(np.asarray(g.exterior.coords)[:4], 6).tolist() for g in geo]
    t["poligono"] = poligonos

    # Textos del tooltip, ya formateados
    t["faltan_t"] = t["brecha_1000m"].map(lambda v: num(v, 1))
    t["esp_t"] = t["esperado_1000m"].map(lambda v: num(v, 1))
    t["obs_t"] = t["n_super_1000m"].map(lambda v: num(v))
    t["pob_t"] = t["pob_1000m"].map(lambda v: num(v))
    t["dist_t"] = t["dist_super_m"].map(dist_aprox)
    t["punt_t"] = t["puntaje_idoneidad"].map(lambda v: num(v))
    t["etiqueta"] = ""
    return t


@st.cache_data
def totales_ciudad() -> pd.DataFrame:
    """Supermercados y habitantes de toda la grilla (incluye lo que el filtro de habitabilidad deja fuera)."""
    filas = []
    for c in CIUDADES:
        g = pd.read_parquet(PROC / f"celdas_{c}_250m.parquet", columns=["n_supermercados", "poblacion_celda"])
        filas.append({"ciudad": c, "supermercados": int(g.n_supermercados.sum()), "habitantes": int(g.poblacion_celda.sum())})
    return pd.DataFrame(filas).set_index("ciudad")


RUTA_REVISION = MODELO / "revision_candidatas.csv"


def version_revision() -> float:
    """Fecha de modificación del archivo de revisión: si Mateo lo actualiza, el caché se renueva solo."""
    return RUTA_REVISION.stat().st_mtime if RUTA_REVISION.is_file() else 0.0


@st.cache_data
def cargar_revision(version: float) -> pd.DataFrame | None:
    if not version:
        return None
    r = pd.read_csv(RUTA_REVISION)
    textos = {"plausible": "Plausible", "ya_tiene": "Ya tiene supermercado", "no_apta": "No apta"}
    r["revision_t"] = r["revision"].astype(str).str.strip().str.lower().map(textos).fillna(r["revision"].astype(str))
    r["nota"] = r.get("nota", pd.Series("", index=r.index)).fillna("")
    return r[["id_celda", "revision_t", "nota"]]


@st.cache_data(show_spinner="Descargando la imagen satelital…", max_entries=200)
def satelital(lat: float, lon: float, numero: str, supermercados: tuple[tuple[float, float], ...]) -> bytes | None:
    """Imagen satelital de la zona con radios de 500 m y 1 km (None si no hay internet)."""
    return imagen_zona(lat, lon, list(supermercados), numero=numero)


@st.cache_data(show_spinner="Recalculando zonas…")
def calcular_candidatas(ciudad: str, dist: int, pct: int, sep: int, n: int, comunas: tuple[str, ...],
                        version_rev: float) -> pd.DataFrame:
    """Aplica la regla del README (src.modelo.elegir_candidatas) con los valores de la barra lateral."""
    t = cargar_predicciones()
    cfg = copy.deepcopy(cargar_config())
    cfg["decision"].update({"sin_supermercado_a_m": dist, "percentil_min_poblacion_1km": pct,
                            "separacion_min_m": sep,
                            # con filtro de comuna se piden todas y después se filtra
                            "n_candidatas_por_ciudad": 10**6 if comunas else n})
    columnas = [c for c in t.columns if c not in ("poligono",)]
    cand = elegir_candidatas(t.loc[t.ciudad == ciudad, columnas], cfg)
    if comunas:
        cand = cand[cand["comuna_t"].isin(comunas)].head(n)
    rev = cargar_revision(version_rev)
    if rev is None:
        cand["revision_t"], cand["nota"] = "Sin revisar", ""
    else:
        cand = cand.merge(rev, on="id_celda", how="left")
        cand["revision_t"] = cand["revision_t"].fillna("Sin revisar")
        cand["nota"] = cand["nota"].fillna("")
    cand["etiqueta"] = "Zona candidata " + cand["ranking"].astype(str) + " · "
    return cand.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Mapas
# ---------------------------------------------------------------------------

TOOLTIP = {
    "html": ("<b>{etiqueta}{comuna_t}</b><br/>"
             "Supermercados faltantes (1 km): <b>{faltan_t}</b><br/>"
             "Esperados: {esp_t} · Existentes: {obs_t}<br/>"
             "Habitantes en 1 km: {pob_t}<br/>"
             "Supermercado más cercano: {dist_t}<br/>"
             "Puntaje de idoneidad: {punt_t}/100"),
    "style": {"backgroundColor": "#ffffff", "color": "#1c1c1a", "fontSize": "12px", "fontFamily": "inherit",
              "border": "1px solid #d9d8d3", "borderRadius": "6px", "padding": "8px"},
}
CAMPOS_TOOLTIP = ["etiqueta", "comuna_t", "faltan_t", "esp_t", "obs_t", "pob_t", "dist_t", "punt_t"]


def capas(celdas: pd.DataFrame, cand: pd.DataFrame, ver_super: bool = True, ver_cand: bool = True,
          radio_zona: bool = False) -> list[pdk.Layer]:
    lista = [pdk.Layer("PolygonLayer", celdas[["poligono", "color"] + CAMPOS_TOOLTIP], id="celdas",
                       get_polygon="poligono", get_fill_color="color", stroked=False, filled=True,
                       pickable=True, auto_highlight=True, highlight_color=[255, 255, 255, 90])]
    if radio_zona and len(cand):
        for r, a in [(1000, 30), (500, 60)]:
            lista.append(pdk.Layer("ScatterplotLayer", cand[["lon", "lat"]], id=f"radio_{r}",
                                   get_position=["lon", "lat"], get_radius=r, filled=True, stroked=True,
                                   get_fill_color=[28, 28, 26, a // 6], get_line_color=[28, 28, 26, 160],
                                   line_width_min_pixels=1.5))
    if ver_super:
        sup = celdas[celdas.n_supermercados > 0]
        lista.append(pdk.Layer("ScatterplotLayer", sup[["lon", "lat"]], id="supermercados",
                               get_position=["lon", "lat"], get_radius=55, radius_min_pixels=2.5,
                               get_fill_color=TINTA + [235], stroked=True, get_line_color=[255, 255, 255, 200],
                               line_width_min_pixels=0.6, pickable=False))
    if ver_cand and len(cand):
        c = cand.copy()
        c["num"] = c["ranking"].astype(str)
        lista.append(pdk.Layer("ScatterplotLayer", c[["lon", "lat", "num"] + CAMPOS_TOOLTIP], id="candidatas",
                               get_position=["lon", "lat"], get_radius=230, radius_min_pixels=10,
                               radius_max_pixels=18, get_fill_color=[255, 255, 255, 240], stroked=True,
                               get_line_color=TINTA + [255], line_width_min_pixels=2, pickable=True))
        lista.append(pdk.Layer("TextLayer", c[["lon", "lat", "num"]], id="numeros",
                               get_position=["lon", "lat"], get_text="num", get_size=12,
                               get_color=TINTA + [255], font_weight=700, get_text_anchor='"middle"',
                               get_alignment_baseline='"center"', pickable=False))
    return lista


def encuadre(df: pd.DataFrame, ancho_px: int = 1100, alto_px: int = 640) -> tuple[float, float, float]:
    """Centro y zoom para que quepa toda la ciudad (proyección Mercator, teselas de 512 px)."""
    # percentiles 1 y 99: unas pocas celdas aisladas en los bordes no achican todo el mapa
    lat0, lat1 = df.lat.quantile([0.01, 0.99])
    lon0, lon1 = df.lon.quantile([0.01, 0.99])
    lat_c = (lat0 + lat1) / 2
    d_lon = max(lon1 - lon0, 1e-3)
    d_lat = max(lat1 - lat0, 1e-3) / np.cos(np.radians(lat_c))
    zoom = min(np.log2(ancho_px * 360 / (512 * d_lon)), np.log2(alto_px * 360 / (512 * d_lat)))
    return lat_c, (lon0 + lon1) / 2, round(float(zoom), 2)


def mapa(lista: list[pdk.Layer], lat: float, lon: float, zoom: float, alto: int = 640, clave: str = "mapa"):
    # map_style=None: Streamlit usa el mapa base claro de Carto según el tema. Sin internet, las celdas
    # se siguen dibujando (sin calles), así que la demo no se cae.
    deck = pdk.Deck(layers=lista, map_provider="carto", map_style=None,
                    initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=0),
                    tooltip=TOOLTIP)
    st.pydeck_chart(deck, height=alto, key=clave)


# ---------------------------------------------------------------------------
# Estado de los filtros
# ---------------------------------------------------------------------------

cfg = cargar_config()
DEF = cfg["decision"]
VALORES_README = {"f_dist": int(DEF["sin_supermercado_a_m"]), "f_pct": int(DEF["percentil_min_poblacion_1km"]),
                  "f_sep": int(DEF["separacion_min_m"]), "f_n": int(DEF["n_candidatas_por_ciudad"])}
for k, v in VALORES_README.items():
    st.session_state.setdefault(k, v)


def volver_al_readme() -> None:
    for k, v in VALORES_README.items():
        st.session_state[k] = v
    for c in CIUDADES:
        st.session_state[f"f_comunas_{c}"] = []


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------

pred = cargar_predicciones()
tot = totales_ciudad()

st.markdown('<div class="sobretitulo">Estudio de localización · Supermercados</div>', unsafe_allow_html=True)
st.title("¿Dónde abrir el próximo supermercado?")
st.markdown(
    '<div class="bajada">Zonas del Gran Santiago y del Gran Concepción con menos supermercados de los que su '
    'población, accesibilidad y comercio permitirían esperar. Sirve como primer filtro para priorizar '
    'sectores antes del estudio de mercado y la visita a terreno.</div>', unsafe_allow_html=True)

ciudad = st.segmented_control("Ciudad", list(CIUDADES), default="stgo", format_func=CIUDADES.get,
                              key="ciudad") or "stgo"
nombre_ciudad = CIUDADES[ciudad]
t = pred[pred.ciudad == ciudad].copy()

# Barra lateral: reglas para elegir zonas (las mismas de config.yaml)
with st.sidebar:
    st.header("Criterios de selección")
    nota(f"Aplicados a {nombre_ciudad}.")
    st.write("")
    dist = st.slider("Distancia mínima al supermercado más cercano (m)", 250, 1500, step=250, key="f_dist")
    pct = st.slider("Población en 1 km: percentil mínimo", 0, 90, step=5, key="f_pct")
    sep = st.slider("Separación mínima entre zonas (m)", 500, 3000, step=250, key="f_sep")
    n = st.slider("Número de zonas", 5, 30, step=1, key="f_n")
    comunas = st.multiselect("Comunas", sorted(t["comuna_t"].unique()), key=f"f_comunas_{ciudad}",
                             placeholder="Todas")
    es_readme = all(st.session_state[k] == v for k, v in VALORES_README.items()) and not comunas
    st.button("Restablecer criterios", on_click=volver_al_readme, disabled=es_readme, width="stretch")

cand = calcular_candidatas(ciudad, dist, pct, sep, n, tuple(comunas), version_revision())
hay_revision = version_revision() > 0  # la revisión en Google Maps se muestra solo si existe el archivo

dentro = int(t["n_supermercados"].sum())
fuera = int(tot.loc[ciudad, "supermercados"]) - dentro
tarjetas([
    ("Habitantes", num(tot.loc[ciudad, "habitantes"]), "Censo 2024"),
    ("Supermercados", num(tot.loc[ciudad, "supermercados"]),
     f"{num(dentro)} dentro del área analizada" if fuera else "OpenStreetMap"),
    ("Celdas analizadas", num(len(t)), "de 250 × 250 m"),
    ("Zonas candidatas", num(len(cand)), "según los criterios de selección"),
])
st.write("")

# Con key, la pestaña elegida queda guardada en la sesión: al cambiar un control (zona, vista, filtros o ciudad)
# la página se vuelve a ejecutar y sigue en la misma pestaña en vez de volver a la primera
tab_mapa, tab_rank, tab_ficha, tab_conf, tab_leer = st.tabs(
    ["Mapa de oportunidades", "Ranking de zonas", "Ficha de zona", "Confiabilidad del modelo",
     "Metodología y limitaciones"], key="pestana")

# ---------------------------------------------------------------------------
# Pestaña 1: mapa
# ---------------------------------------------------------------------------

with tab_mapa:
    seccion(f"Oportunidades de apertura · {nombre_ciudad}")
    variable = st.segmented_control(
        "Colorear por", ["faltan", "puntaje", "poblacion"], default="faltan", key="color_mapa",
        format_func={"faltan": "Supermercados faltantes (1 km)", "puntaje": "Puntaje de idoneidad",
                     "poblacion": "Habitantes en 1 km"}.get) or "faltan"
    interruptores = st.container(horizontal=True, gap="large")
    ver_super = interruptores.toggle("Supermercados existentes", value=True)
    ver_cand = interruptores.toggle("Zonas candidatas", value=True)

    if variable == "faltan":
        t["color"] = colores_faltantes(t["brecha_1000m"]).tolist()
        leyenda("Supermercados faltantes en un radio de 1 km (esperados menos existentes)",
                [FRIO, NEUTRO, CALIDO],
                [f"−{TOPE_ESCALA} o menos: excedente", "0: equilibrio", f"+{TOPE_ESCALA} o más: déficit"])
    elif variable == "puntaje":
        t["color"] = colores_secuenciales(t["puntaje_idoneidad"], 0, 100).tolist()
        leyenda("Puntaje de idoneidad (percentil dentro de la ciudad)",
                [SEC_CLARO, SEC_OSCURO], ["0", "50", "100"])
    else:
        hi = float(t["pob_1000m"].quantile(0.95))
        t["color"] = colores_secuenciales(t["pob_1000m"], 0, hi).tolist()
        leyenda("Habitantes en un radio de 1 km", [SEC_CLARO, SEC_OSCURO],
                ["0", num(hi / 2), f"{num(hi)} o más"])

    lat_c, lon_c, zoom = encuadre(t, alto_px=720)
    mapa(capas(t, cand, ver_super, ver_cand), lat_c, lon_c, zoom, alto=720, clave=f"mapa_{ciudad}")
    nota("Celdas de 250 × 250 m. Los valores se calculan en un radio de 1 km. Al pasar el cursor sobre una "
         "celda se muestra su detalle.")

# ---------------------------------------------------------------------------
# Pestaña 2: ranking
# ---------------------------------------------------------------------------

with tab_rank:
    if cand.empty:
        st.warning("Ninguna zona cumple los criterios actuales. Reduzca la distancia mínima o el percentil de población.")
    else:
        seccion(f"Zonas candidatas · {nombre_ciudad}")
        orden = st.columns([1, 2.5])[0].selectbox(
            "Ordenar por", ["Ranking", "Supermercados faltantes", "Habitantes en 1 km",
                            "Distancia al supermercado más cercano"], index=0)
        col_orden = {"Ranking": ("ranking", True), "Supermercados faltantes": ("brecha_1000m", False),
                     "Habitantes en 1 km": ("pob_1000m", False),
                     "Distancia al supermercado más cercano": ("dist_super_m", False)}[orden]
        r = cand.sort_values(col_orden[0], ascending=col_orden[1])
        tabla = pd.DataFrame({
            "#": r["ranking"],
            "Comuna": r["comuna_t"],
            "Ubicación": r["mapa"],
            "Revisión": r["revision_t"],
            "Faltantes (1 km)": r["brecha_1000m"].map(lambda v: num(v, 1)),
            "Esperados (1 km)": r["esperado_1000m"].map(lambda v: num(v, 1)),
            "Existentes (1 km)": r["n_super_1000m"].map(num),
            "Habitantes (1 km)": r["pob_1000m"].map(num),
            "Más cercano (m)": r["dist_super_m"].map(lambda v: dist_aprox(v, "")),
            "Paraderos (500 m)": r["paraderos_500m"].map(num),
            "Comercios (500 m)": r["comercio_500m"].map(num),
            "Nota": r["nota"],
        })
        if not hay_revision:
            tabla = tabla.drop(columns="Revisión")
        if not (r["nota"] != "").any():
            tabla = tabla.drop(columns="Nota")
        st.dataframe(
            tabla, hide_index=True, width="stretch",
            height=min(35 * (len(tabla) + 1) + 3, 760),
            column_config={
                "#": st.column_config.NumberColumn(width="small"),
                "Ubicación": st.column_config.LinkColumn(display_text="Google Maps"),
                "Faltantes (1 km)": st.column_config.TextColumn(help="Supermercados esperados menos existentes en 1 km"),
                "Más cercano (m)": st.column_config.TextColumn(help="Distancia aproximada, medida entre centros de celda."),
                "Revisión": st.column_config.TextColumn(help="Revisión manual en Google Maps: plausible, ya tiene "
                                                             "supermercado (OSM no lo registra) o no apta."),
            },
        )
        notas = []
        if comunas:
            notas.append("El número es la posición de la zona en el ranking de toda la ciudad.")
        if hay_revision:
            notas.append(f"Zonas revisadas en Google Maps: {(cand['revision_t'] != 'Sin revisar').sum()} de {len(cand)}.")
        if notas:
            nota(" ".join(notas))

        descarga = pd.DataFrame({
            "ciudad": nombre_ciudad, "ranking": r["ranking"], "comuna": r["comuna_t"],
            "supermercados_faltantes_1km": r["brecha_1000m"].round(2),
            "esperados_1km": r["esperado_1000m"].round(2), "hay_1km": r["n_super_1000m"],
            "habitantes_1km": r["pob_1000m"], "distancia_supermercado_m": r["dist_super_m"],
            "paraderos_500m": r["paraderos_500m"], "comercios_500m": r["comercio_500m"],
            "puntaje_idoneidad": r["puntaje_idoneidad"], "revision": r["revision_t"], "nota": r["nota"],
            "latitud": r["lat"], "longitud": r["lon"], "google_maps": r["mapa"], "id_celda": r["id_celda"],
        })
        if not hay_revision:
            descarga = descarga.drop(columns=["revision", "nota"])
        st.write("")
        st.download_button("Descargar CSV",
                           descarga.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                           file_name=f"zonas_candidatas_{ciudad}.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# Pestaña 3: ficha de zona
# ---------------------------------------------------------------------------

with tab_ficha:
    if cand.empty:
        st.info("No hay zonas candidatas con los criterios actuales.")
    else:
        seccion(f"Ficha de zona · {nombre_ciudad}")
        opciones = cand.sort_values("ranking")
        elegida = st.selectbox(
            "Zona", opciones.index,
            format_func=lambda i: f"{opciones.at[i, 'ranking']}. {opciones.at[i, 'comuna_t']} "
                                  f"({num(opciones.at[i, 'brecha_1000m'], 1)} faltantes)")
        z = opciones.loc[elegida]
        med = t[["pob_1000m", "paraderos_500m", "comercio_500m", "vias_km_500m", "esperado_1000m",
                 "n_super_1000m"]].median()

        st.subheader(f"Zona {z['ranking']} · {z['comuna_t']}")
        plural = "s" if z["n_super_1000m"] != 1 else ""
        st.markdown(
            f'<div class="destacado">En un radio de 1 km viven {num(z["pob_1000m"])} personas y existe'
            f'{"n" if plural else ""} {num(z["n_super_1000m"])} supermercado{plural}. Según su población, vías y '
            f'comercio, el modelo esperaría {num(z["esperado_1000m"], 1)}, por lo que faltarían '
            f'<b>{num(z["brecha_1000m"], 1)}</b>. El supermercado más cercano está a unos '
            f'{dist_aprox(z["dist_super_m"]).removeprefix("≈ ")}.</div>', unsafe_allow_html=True)

        tarjetas([
            ("Faltantes (1 km)", num(z["brecha_1000m"], 1), "esperados menos existentes"),
            ("Esperados (1 km)", num(z["esperado_1000m"], 1), f"mediana de la ciudad: {num(med['esperado_1000m'], 1)}"),
            ("Existentes (1 km)", num(z["n_super_1000m"]), f"mediana de la ciudad: {num(med['n_super_1000m'])}"),
            ("Puntaje de idoneidad", f"{num(z['puntaje_idoneidad'])}/100", "percentil en la ciudad"),
        ])
        st.write("")

        izq, der = st.columns([1.25, 1])
        with izq:
            filas = [("Habitantes en 1 km", "pob_1000m", 0, ""), ("Paraderos en 500 m", "paraderos_500m", 0, ""),
                     ("Comercios en 500 m", "comercio_500m", 0, ""), ("Vías principales en 500 m", "vias_km_500m", 1, " km")]
            comp = pd.DataFrame([{
                "Entorno": nombre, "Zona": num(z[col], d) + u, "Mediana": num(med[col], d) + u,
                "Veces la mediana": f"{num(z[col] / med[col], 1)}×" if med[col] > 0 else "—",
            } for nombre, col, d, u in filas])
            st.dataframe(comp, hide_index=True, width="stretch")
            nota("Mediana de las celdas analizadas de la ciudad; «—» cuando la mediana es 0.")
            if hay_revision:
                st.markdown(f"**Revisión en Google Maps:** {z['revision_t']}" + (f". {z['nota']}" if z["nota"] else ""))
            b1, b2 = st.columns(2)
            b1.link_button("Ver en Google Maps", z["mapa"], width="stretch")
            b2.link_button("Buscar supermercados cerca", width="stretch",
                           url=f"https://www.google.com/maps/search/supermercado/@{z['lat']},{z['lon']},16z")
            nota("Cada zona es un sector a evaluar, no un terreno específico. El análisis no considera precios de "
                 "suelo, terrenos disponibles ni ingresos.")
        with der:
            vista = st.segmented_control("Vista", ["satelital", "faltantes"], default="satelital",
                                         key="vista_ficha", label_visibility="collapsed",
                                         format_func={"satelital": "Imagen satelital",
                                                      "faltantes": "Supermercados faltantes"}.get) or "satelital"
            cerca = t[(t.x - z["x"]).abs().le(2500) & (t.y - z["y"]).abs().le(2500)].copy()
            img = None
            if vista == "satelital":
                sup = cerca[cerca.n_supermercados > 0]
                img = satelital(round(float(z["lat"]), 6), round(float(z["lon"]), 6), str(z["ranking"]),
                                tuple(zip(sup.lat.round(6), sup.lon.round(6))))
                if img is None:
                    st.info("No se pudo descargar la imagen satelital (se necesita internet). Se muestra el mapa.")
            if img is not None:
                st.image(img, width="stretch")
                nota("Círculos de 500 m y 1 km alrededor de la zona. Puntos amarillos: supermercados de "
                     f"OpenStreetMap, en el centro de su celda. {ATRIBUCION}.")
            else:
                cerca["color"] = colores_faltantes(cerca["brecha_1000m"]).tolist()
                mapa(capas(cerca, cand[cand.id_celda == z["id_celda"]], radio_zona=True), z["lat"], z["lon"], 12.9,
                     alto=430, clave=f"mapa_ficha_{ciudad}")
                nota("Radios de 500 m y 1 km alrededor de la zona. Color según supermercados faltantes en 1 km.")

# ---------------------------------------------------------------------------
# Pestaña 4: confiabilidad
# ---------------------------------------------------------------------------

with tab_conf:
    comp = pd.read_csv(MODELO / "comparacion_modelos.csv")
    ic = pd.read_csv(MODELO / "prueba_final_intervalos.csv").set_index(["ciudad", "metrica"])
    pr = pd.read_csv(MODELO / "precision_recall_top.csv")
    final = comp[(comp.conjunto.str.startswith("prueba final")) & (comp.clave == "gbm")].set_index("ciudad")
    top1 = pr[(pr.ciudad == "ambas") & (pr.top_pct == 1)].iloc[0]

    seccion("Desempeño en la prueba final")
    st.markdown(
        '<div class="bajada" style="margin-bottom:0.8rem">Métricas calculadas sobre el 20% de los bloques '
        'de 3 km que se reservó al inicio y que el modelo no utilizó en el entrenamiento. La evaluación se '
        'realizó una sola vez.</div>', unsafe_allow_html=True)
    d2, d2_inf, d2_sup = (final.loc["ambas", "d2_poisson"], ic.loc[("ambas", "d2_poisson"), "ic95_inf"],
                          ic.loc[("ambas", "d2_poisson"), "ic95_sup"])
    tarjetas([
        ("Devianza explicada (D²)", num(d2, 2), f"intervalo 95%: {num(d2_inf, 2)} a {num(d2_sup, 2)}"),
        ("Captura en el 5% superior", f"{num(final.loc['ambas', 'captura_top5'])}%",
         f"de los supermercados; al azar, 5%"),
        ("Precisión en el 1% superior", f"{num(top1['precision'])}%",
         f"{num(top1['precision'] / top1['tasa_base'])} veces la tasa al azar ({num(top1['tasa_base'], 1)}%)"),
    ])

    g1, g2 = st.columns(2, gap="large")
    with g1:
        seccion("Celdas con supermercado según puntaje")
        d = pr[pr.ciudad == "ambas"].copy()
        d["Celdas marcadas"] = d["top_pct"].astype(str) + "% superior"
        base = float(d["tasa_base"].iloc[0])
        d["etiqueta"] = d["precision"].map(lambda v: f"{num(v)}%")
        barras = alt.Chart(d).mark_bar(color=ACENTO, size=40).encode(
            x=alt.X("Celdas marcadas:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelColor=GRIS)),
            y=alt.Y("precision:Q", title="% de celdas con supermercado",
                    axis=alt.Axis(grid=True, gridColor="#efeee9", labelColor=GRIS, titleColor=GRIS)),
            tooltip=[alt.Tooltip("Celdas marcadas:N"), alt.Tooltip("precision:Q", format=".0f", title="%")])
        regla = alt.Chart(pd.DataFrame({"y": [base]})).mark_rule(color="#8a8984", strokeDash=[4, 3]).encode(y="y:Q")
        valores = barras.mark_text(dy=-8, color="#1c1c1a").encode(text="etiqueta:N")
        st.altair_chart((barras + valores + regla).properties(height=290).configure_view(stroke=None),
                        width="stretch")
        nota(f"Línea punteada: proporción esperada al azar ({num(base, 1)}%).")
    with g2:
        seccion("Variables con mayor influencia")
        nombres = {
            "conteo_pharmacy": "Farmacias en la celda", "vias_km_500m": "Vías principales en 500 m",
            "vias_km_1000m": "Vías principales en 1 km", "dist_paradero_m": "Distancia al paradero más cercano",
            "es_ccp": "Ciudad", "comercio_500m": "Comercio en 500 m",
            "dist_via_principal_m": "Distancia a una vía principal", "poblacion_celda": "Habitantes de la celda",
            "educacion_500m": "Establecimientos educacionales en 500 m", "residencial_1000m": "Uso residencial en 1 km",
            "largo_vias_m": "Vías principales en la celda", "conteo_convenience": "Almacenes en la celda",
        }
        imp = pd.read_csv(MODELO / "importancia_variables.csv").head(10)
        imp["Variable"] = imp["variable"].map(nombres).fillna(imp["variable"])
        graf = alt.Chart(imp).mark_bar(color=ACENTO, size=16).encode(
            y=alt.Y("Variable:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, labelColor="#3a3936")),
            x=alt.X("caida_d2:Q", title="Pérdida de D² al permutar la variable",
                    axis=alt.Axis(grid=True, gridColor="#efeee9", labelColor=GRIS, titleColor=GRIS)),
            tooltip=[alt.Tooltip("Variable:N"), alt.Tooltip("caida_d2:Q", format=".3f", title="Pérdida de D²")])
        st.altair_chart(graf.properties(height=290).configure_view(stroke=None), width="stretch")

    seccion("Método de validación")
    st.markdown(
        "Las celdas cercanas tienden a parecerse hasta unos 2 a 3 km, por lo que una partición aleatoria "
        "sobrestimaría el desempeño. Las celdas se agruparon en **bloques de 3 km**: el 80% se usó para elegir el "
        "modelo mediante validación cruzada de 5 partes y el 20% restante se reservó para la prueba final.\n\n"
        "Una celda con puntaje alto y sin supermercado cercano no es un error del modelo: corresponde a un lugar "
        "con características similares a donde hoy operan supermercados, y es ahí donde se identifican las "
        "oportunidades."
    )
    with st.expander("Resultados por ciudad"):
        filas = []
        for cc, nombre in [("stgo", "Gran Santiago"), ("ccp", "Gran Concepción"), ("ambas", "Ambas")]:
            filas.append({
                "Ciudad": nombre,
                "D²": f"{num(final.loc[cc, 'd2_poisson'], 2)} ({num(ic.loc[(cc, 'd2_poisson'), 'ic95_inf'], 2)}–"
                      f"{num(ic.loc[(cc, 'd2_poisson'), 'ic95_sup'], 2)})",
                "Captura en el 5% superior": f"{num(final.loc[cc, 'captura_top5'])}%",
                "Precisión en el 1% superior":
                    f"{num(pr[(pr.ciudad == cc) & (pr.top_pct == 1)]['precision'].iloc[0])}%",
            })
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
        nota("Concepción tiene menos bloques en la prueba final (22 frente a 46), por lo que su intervalo es más amplio.")

# ---------------------------------------------------------------------------
# Pestaña 5: cómo leer y limitaciones
# ---------------------------------------------------------------------------

with tab_leer:
    l1, l2 = st.columns(2, gap="large")
    with l1:
        seccion("Definiciones")
        st.markdown(f"""
**Supermercados faltantes (1 km).** Diferencia entre los supermercados que el modelo espera en un radio de 1 km
y los que existen. Un valor positivo indica que el entorno tiene menos supermercados de los que su población,
vías y comercio permitirían esperar. Es una medida relativa: una zona puede tener supermercados y aun así
presentar faltantes.

**Puntaje de idoneidad (0 a 100).** Percentil, dentro de cada ciudad, de cuánto se parece la celda a los lugares
donde hoy operan supermercados. Describe el lugar y no la competencia: una celda con puntaje alto puede estar
rodeada de supermercados.

**Zonas candidatas.** Celdas con supermercados faltantes, sin un supermercado a menos de
{VALORES_README['f_dist']} m, con población en 1 km sobre la mediana de la ciudad y separadas entre sí por al
menos {num(VALORES_README['f_sep'])} m. Los criterios pueden ajustarse en el panel lateral.
""")
    with l2:
        seccion("Limitaciones")
        st.markdown("""
- OpenStreetMap puede omitir supermercados o registrarlos con otra categoría, en especial en zonas muy
  comerciales. Cada zona debe verificarse antes de considerarla una oportunidad.
- El análisis no incorpora ingresos de los hogares, precios de suelo, terrenos disponibles, normativa ni ventas.
- El modelo aprende de las decisiones de localización pasadas, incluidos sus sesgos.
- Las zonas representan sectores, no terrenos específicos; los resultados varían levemente con el tamaño y la
  posición de la grilla.
- La población proviene del Censo 2024 y no considera a personas fuera de manzanas censales urbanas.
""")
        st.markdown('<div class="destacado">El análisis indica dónde mirar, no dónde invertir.</div>',
                    unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Pie
# ---------------------------------------------------------------------------

st.write("")
st.markdown(f'<div class="nota" style="border-top:1px solid {LINEA}; padding-top:0.8rem; margin-top:1.5rem">'
            f'Fuentes: Censo de Población y Vivienda 2024 (INE); OpenStreetMap, extracto del '
            f'{fecha_larga(cfg["osm_fecha_descarga"])}.</div>', unsafe_allow_html=True)
