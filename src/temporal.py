"""Exploración: ¿los supermercados que aparecieron después del Censo 2024 cayeron donde había brecha?

Idea del profesor: la oferta sigue a la demanda. Si el modelo capta la demanda, los supermercados que
aparecen después del Censo deberían caer más en las celdas que, antes del Censo, tenían una brecha alta.

Pasos:

1. `extraer`: lee dos extractos de OpenStreetMap de Geofabrik y guarda todos los comercios (shop=*) de las
   dos ciudades en un CSV chico. Geofabrik guarda un extracto de Chile cada 1 de enero; el último antes del
   Censo (levantado entre marzo y julio de 2024) es el del 1 de enero de 2024, y el reciente es el del
   1 de octubre de 2026, el mismo momento que usa el ETL.
2. `comparar`: marca cada supermercado como `se_mantiene`, `nuevo` o `eliminado`. Un `nuevo` es
   `recategorizado` si en 2024 ya estaba en OSM como otro comercio (por ejemplo, un minimarket que pasó a
   supermercado) y `creado` si no.
3. `tabla_antes`: cuenta los supermercados de 2024 en las mismas celdas de 250 m y recalcula la
   competencia (supermercados a 500 m y 1 km, distancia al más cercano).
4. `brecha_antes`: el mismo gradient boosting del modelo final (la configuración elegida en
   `resultados/modelo/ajuste_gradient_boosting.csv`), entrenado con los supermercados de 2024 y con
   predicciones fuera de muestra (5 particiones por bloques de 3 km). Brecha en 1 km calibrada por ciudad.
5. `prueba`: qué parte de los supermercados nuevos cae en el 5, 10 y 20% de celdas con mayor brecha en
   2024, contra lo que se esperaría al azar y contra dos reglas simples (más habitantes en 1 km y mayor
   puntaje del modelo).

Ojo: la fecha de OSM es cuando alguien mapeó el supermercado, no cuando abrió. Un "nuevo" puede ser un
local antiguo que nadie había mapeado. Por eso el resultado es exploratorio.

Uso desde la raíz del repositorio, con los dos extractos en data/raw/:

    python -m src.temporal extraer     # lee los .osm.pbf (unos minutos) y guarda los CSV de comercios
    python -m src.temporal             # compara, entrena el modelo de 2024 y hace la prueba
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from src import features
from src import modelo as mod
from src.etl import _log, cargar_config

EXTRACTOS = {"antes": ("2024-01-01", "data/raw/chile-240101.osm.pbf"),
             "despues": ("2026-10-01", "data/raw/chile-261001.osm.pbf")}
SALIDA = Path("resultados/temporal")
PCTS = [5, 10, 20]


# ---------------------------------------------------------------------------
# 1. Comercios de OSM en dos fechas (extractos de Geofabrik)
# ---------------------------------------------------------------------------

def cajas(cfg: dict) -> dict[str, tuple[float, float, float, float]]:
    """Rectángulo lon/lat de la grilla de cada ciudad."""
    salida = {}
    for c, ciudad in cfg["ciudades"].items():
        g = pd.read_parquet(Path(cfg["rutas"]["processed"]) / f"celdas_{c}_250m.parquet", columns=["x", "y"])
        caja = gpd.GeoSeries(gpd.points_from_xy([g.x.min() - 250, g.x.max() + 250], [g.y.min() - 250, g.y.max() + 250]),
                             crs=ciudad["crs_utm"]).to_crs(4326)
        salida[c] = (caja.x.min(), caja.y.min(), caja.x.max(), caja.y.max())
    return salida


def _etiqueta(otras: pd.Series, clave: str) -> pd.Series:
    return otras.fillna("").str.extract(rf'"{clave}"=>"([^"]*)"', expand=False).fillna("")


def extraer_comercios(ruta_osm: str | Path, cfg: dict) -> pd.DataFrame:
    """Todos los comercios (shop=*) de un archivo de OSM dentro de las dos ciudades."""
    _log(f"Leyendo puntos de {ruta_osm}")
    pts = pyogrio.read_dataframe(ruta_osm, layer="points", where="other_tags LIKE '%\"shop\"=>%'",
                                 columns=["osm_id", "name", "other_tags"])
    pts = pd.DataFrame({"osm_id": "node/" + pts["osm_id"].astype(str), "nombre": pts["name"].fillna(""),
                        "tipo": _etiqueta(pts["other_tags"], "shop"), "marca": _etiqueta(pts["other_tags"], "brand"),
                        "lon": pts.geometry.x, "lat": pts.geometry.y})
    _log(f"Leyendo polígonos de {ruta_osm}")
    pol = pyogrio.read_dataframe(ruta_osm, layer="multipolygons", where="shop IS NOT NULL",
                                 columns=["osm_id", "osm_way_id", "name", "shop", "other_tags"])
    centro = pol.geometry.to_crs(3857).centroid.to_crs(4326)
    pol = pd.DataFrame({"osm_id": np.where(pol["osm_way_id"].notna(), "way/" + pol["osm_way_id"].astype(str),
                                           "relation/" + pol["osm_id"].astype(str)),
                        "nombre": pol["name"].fillna(""), "tipo": pol["shop"], "marca": _etiqueta(pol["other_tags"], "brand"),
                        "lon": centro.x, "lat": centro.y})
    todos = pd.concat([pts, pol], ignore_index=True)
    todos["ciudad"] = ""
    for c, (x0, y0, x1, y1) in cajas(cfg).items():
        todos.loc[todos.lon.between(x0, x1) & todos.lat.between(y0, y1), "ciudad"] = c
    return todos[todos.ciudad != ""].reset_index(drop=True)


def extraer(cfg: dict) -> None:
    """Lee los dos extractos de data/raw/ y guarda los comercios de cada fecha en resultados/temporal/."""
    SALIDA.mkdir(parents=True, exist_ok=True)
    for fecha, ruta in EXTRACTOS.values():
        comercios = extraer_comercios(ruta, cfg)
        comercios.to_csv(SALIDA / f"comercios_osm_{fecha}.csv", index=False)
        _log(f"{fecha}: {len(comercios):,} comercios, {(comercios.tipo == 'supermarket').sum()} supermercados")


def comparar() -> pd.DataFrame:
    """Supermercados de las dos fechas con su estado (se mantiene, nuevo o eliminado)."""
    (f_antes, _), (f_despues, _) = EXTRACTOS["antes"], EXTRACTOS["despues"]
    antes = pd.read_csv(SALIDA / f"comercios_osm_{f_antes}.csv", keep_default_na=False)
    despues = pd.read_csv(SALIDA / f"comercios_osm_{f_despues}.csv", keep_default_na=False)
    s_antes = antes[antes.tipo == "supermarket"].assign(foto="antes", fecha=f_antes)
    s_despues = despues[despues.tipo == "supermarket"].assign(foto="despues", fecha=f_despues)
    fotos = pd.concat([s_antes, s_despues], ignore_index=True)
    ids_antes, ids_despues = set(s_antes.osm_id), set(s_despues.osm_id)
    fotos["estado"] = np.select(
        [fotos.osm_id.isin(ids_antes) & fotos.osm_id.isin(ids_despues), fotos.osm_id.isin(ids_despues)],
        ["se_mantiene", "nuevo"], "eliminado")
    otro_comercio_antes = set(antes.loc[antes.tipo != "supermarket", "osm_id"])
    fotos["tipo_nuevo"] = np.where(fotos.estado != "nuevo", "",
                                   np.where(fotos.osm_id.isin(otro_comercio_antes), "recategorizado", "creado"))
    return fotos


# ---------------------------------------------------------------------------
# 2. Tabla del modelo con los supermercados al Censo
# ---------------------------------------------------------------------------

def a_celdas(puntos: pd.DataFrame, cfg: dict, tamano: int = 250) -> pd.Series:
    """Celda de la grilla (id_celda) de cada punto, con el mismo origen que el ETL."""
    ids = pd.Series(index=puntos.index, dtype=object)
    for c, idx in puntos.groupby("ciudad").groups.items():
        g = pd.read_parquet(Path(cfg["rutas"]["processed"]) / f"celdas_{c}_{tamano}m.parquet", columns=["ix", "iy", "x", "y"])
        x0 = float((g.x - (g.ix + 0.5) * tamano).iloc[0])
        y0 = float((g.y - (g.iy + 0.5) * tamano).iloc[0])
        pts = gpd.GeoSeries(gpd.points_from_xy(puntos.loc[idx, "lon"], puntos.loc[idx, "lat"]), crs=4326) \
            .to_crs(cfg["ciudades"][c]["crs_utm"])
        ix = np.floor((pts.x.to_numpy() - x0) / tamano).astype(int)
        iy = np.floor((pts.y.to_numpy() - y0) / tamano).astype(int)
        ids.loc[idx] = [f"{c}_{tamano}_{a}_{b}" for a, b in zip(ix, iy)]
    return ids


def tabla_antes(cfg: dict, fotos: pd.DataFrame) -> pd.DataFrame:
    """Tabla del modelo (celdas habitables) con los supermercados y la competencia de 2024."""
    antes = fotos[fotos.foto == "antes"].copy()
    antes["id_celda"] = a_celdas(antes, cfg)
    conteo = antes.groupby("id_celda").size()
    partes = []
    for c in cfg["ciudades"]:
        g = pd.read_parquet(Path(cfg["rutas"]["processed"]) / f"celdas_{c}_250m.parquet",
                            columns=["id_celda", "ix", "iy", "tamano_m"])
        g["n_supermercados"] = g["id_celda"].map(conteo).fillna(0).astype(int)
        tam = float(g["tamano_m"].iloc[0])
        g["n_super_500m"] = features.suma_entorno(g, g["n_supermercados"], 500, tam).round().astype("int32")
        g["n_super_1000m"] = features.suma_entorno(g, g["n_supermercados"], 1000, tam).round().astype("int32")
        g["dist_super_m"] = features.distancia_a(g, g["n_supermercados"] > 0, tam).round(1)
        partes.append(g.drop(columns=["ix", "iy", "tamano_m"]))
    competencia = pd.concat(partes).set_index("id_celda")
    tabla = mod.cargar_tabla(cfg)
    actual = tabla[["id_celda", "n_supermercados"]].rename(columns={"n_supermercados": "n_supermercados_actual"})
    tabla = tabla.drop(columns=list(competencia.columns)).join(competencia, on="id_celda")
    return tabla.merge(actual, on="id_celda")


# ---------------------------------------------------------------------------
# 3. Modelo y brecha al Censo
# ---------------------------------------------------------------------------

def params_elegidos() -> dict:
    """Configuración del gradient boosting elegida en el modelo final (mayor D² en desarrollo)."""
    g = pd.read_csv("resultados/modelo/ajuste_gradient_boosting.csv").iloc[0]
    return {"learning_rate": float(g.learning_rate), "max_iter": int(g.max_iter), "max_leaf_nodes": int(g.max_leaf_nodes),
            "min_samples_leaf": int(g.min_samples_leaf), "l2_regularization": float(g.l2_regularization)}


def brecha_antes(cfg: dict, tabla: pd.DataFrame) -> pd.DataFrame:
    m = cfg["modelo"]
    X = mod.matriz_x(tabla, cfg)
    y = tabla["n_supermercados"].to_numpy(dtype=float)
    w = mod.pesos_por_ciudad(tabla) if m["pesos_por_ciudad"] else None
    div = mod.divisiones_espaciales(tabla, m["bloque_validacion_m"], m["n_folds"])
    mu = mod.predicciones_fuera_de_muestra(mod.crear_gbm(cfg, params_elegidos()), X, y, w, div)
    pred, _ = mod.agregar_brecha(tabla, mu, cfg)
    return pred


# ---------------------------------------------------------------------------
# 4. Prueba: ¿los nuevos cayeron donde había brecha?
# ---------------------------------------------------------------------------

def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    m = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return 100 * (c - m), 100 * (c + m)


def prueba(pred: pd.DataFrame, fotos: pd.DataFrame, cfg: dict, tipos=("creado", "recategorizado")) -> pd.DataFrame:
    radio = cfg["decision"]["radio_brecha_m"]
    nuevos = fotos[(fotos.estado == "nuevo") & fotos.tipo_nuevo.isin(tipos)].copy()
    nuevos["id_celda"] = a_celdas(nuevos, cfg)
    reglas = {"Brecha en 2024 (modelo)": f"brecha_{radio}m", "Puntaje del modelo": "esperado",
              "Habitantes en 1 km": "pob_1000m"}
    filas = []
    for ciudad in [*cfg["ciudades"], "ambas"]:
        p = pred if ciudad == "ambas" else pred[pred.ciudad == ciudad]
        n_ = nuevos[nuevos.id_celda.isin(p.id_celda)]
        for nombre, col in reglas.items():
            # el top se calcula dentro de cada ciudad, así "ambas" no mezcla escalas
            pct_rank = p.groupby("ciudad")[col].rank(pct=True, method="first")
            rank = dict(zip(p.id_celda, pct_rank))
            r_nuevos = n_.id_celda.map(rank).to_numpy()
            fila = {"ciudad": ciudad, "regla": nombre, "supermercados_nuevos": len(n_)}
            for pct in PCTS:
                k = int((r_nuevos > 1 - pct / 100).sum())
                lo, hi = _wilson(k, len(n_))
                fila[f"en_top{pct}"] = 100 * k / max(len(n_), 1)
                fila[f"en_top{pct}_ic_inf"], fila[f"en_top{pct}_ic_sup"] = lo, hi
            # percentil medio de las celdas de los nuevos (0,5 = como el azar)
            fila["percentil_medio"] = float(np.mean(r_nuevos)) if len(n_) else math.nan
            filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Corrida completa
# ---------------------------------------------------------------------------

def ejecutar(cfg: dict) -> dict:
    SALIDA.mkdir(parents=True, exist_ok=True)
    fotos = comparar()
    fotos["id_celda"] = a_celdas(fotos, cfg)
    tabla = tabla_antes(cfg, fotos)
    fotos["en_area"] = fotos["id_celda"].isin(tabla["id_celda"])  # celdas habitables del modelo
    fotos.to_csv(SALIDA / "supermercados_2024_y_2026.csv", index=False)
    resumen = (fotos[fotos.en_area]
               .assign(cambio=lambda d: d.estado + np.where(d.tipo_nuevo != "", " (" + d.tipo_nuevo + ")", ""))
               .drop_duplicates("osm_id").groupby(["ciudad", "cambio"]).size().unstack(fill_value=0))
    resumen.to_csv(SALIDA / "resumen_cambios.csv")
    _log(f"Cambios en OSM (celdas habitables):\n{resumen}")

    pred = brecha_antes(cfg, tabla)
    resultado = prueba(pred, fotos, cfg)
    resultado_creados = prueba(pred, fotos, cfg, tipos=("creado",))
    resultado.round(3).to_csv(SALIDA / "prueba_temporal.csv", index=False)
    resultado_creados.round(3).to_csv(SALIDA / "prueba_temporal_solo_creados.csv", index=False)
    radio = cfg["decision"]["radio_brecha_m"]
    pred[["id_celda", "ciudad", "x", "y", "n_supermercados", "n_supermercados_actual", "esperado",
          f"esperado_{radio}m", f"n_super_{radio}m", f"brecha_{radio}m", "pob_1000m"]] \
        .to_parquet(SALIDA / "brecha_2024_250m.parquet", index=False)
    with open(SALIDA / "parametros.json", "w", encoding="utf-8") as f:
        json.dump({"extractos": {k: v[0] for k, v in EXTRACTOS.items()}, "params_gbm": params_elegidos()},
                  f, ensure_ascii=False, indent=2)
    return {"fotos": fotos, "resumen": resumen, "tabla": tabla, "pred": pred, "prueba": resultado,
            "prueba_creados": resultado_creados}


if __name__ == "__main__":
    cfg = cargar_config()
    if len(sys.argv) > 1 and sys.argv[1] == "extraer":
        extraer(cfg)
    else:
        r = ejecutar(cfg)
        print(r["prueba"].to_string(index=False))
