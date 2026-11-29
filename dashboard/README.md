# Dashboard: ¿Dónde abrir el próximo supermercado?

Prototipo para equipos de expansión de cadenas de supermercados. Muestra, en el Gran Santiago y el Gran Concepción, cuántos supermercados faltan en 1 km a la redonda de cada celda de 250 m respecto de lo que espera el modelo, y un ranking de zonas candidatas que se recalcula al cambiar las reglas de decisión.

## Cómo abrirlo

Desde la raíz del repositorio, con las dependencias de `requirements.txt` instaladas:

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Se abre en el navegador en `http://localhost:8501`. No necesita los datos crudos: lee `data/processed/predicciones_250m.parquet`, `data/processed/celdas_<ciudad>_250m.parquet`, `resultados/modelo/` y la sección `decision` de `config.yaml`. El mapa base (calles) se descarga de Carto, así que necesita internet; sin conexión, las celdas se siguen viendo, pero sin calles. Requiere Streamlit 1.65 o superior, que funciona con Python 3.10; si la versión instalada es más antigua, el dashboard lo avisa al abrirse. La apariencia (tipografías IBM Plex Sans y Source Serif 4, colores y barra de herramientas mínima) está en `.streamlit/config.toml`.

## Qué muestra cada pestaña

- **Mapa de oportunidades.** Las 19.128 celdas habitables de Santiago o las 5.820 de Concepción, coloreadas por supermercados faltantes en 1 km (esperados − observados). La escala es divergente y se recorta en ±3, lo que cubre el 98% de las celdas: rojo donde faltan, azul donde hay más de los esperados y gris cerca de lo esperado. También se puede colorear por puntaje de idoneidad o por habitantes en 1 km. Encima van los supermercados actuales y las zonas candidatas con su número de ranking, y al pasar el mouse por una celda se ve su detalle.
- **Ranking de zonas.** Tabla de zonas candidatas con comuna, enlace a Google Maps, faltantes, esperados, observados, habitantes, distancia al supermercado más cercano, paraderos y comercio. Si existe `resultados/modelo/revision_candidatas.csv` (columnas `id_celda`, `revision` y `nota`), se agrega la revisión manual en Google Maps y las zonas sin revisión aparecen como "Sin revisar". Con un filtro de comuna, el número de cada zona sigue siendo su posición en el ranking de toda la ciudad. Las reglas se cambian en la barra lateral y las zonas se recalculan con `src.modelo.elegir_candidatas`, la misma función del modelo. El botón "Restablecer criterios" vuelve a los valores de `config.yaml`. La tabla se puede descargar en CSV (separador `;` y coma decimal, para Excel en español).
- **Ficha de zona.** Para la candidata elegida: una frase que la resume, sus métricas, la comparación del entorno con la mediana de la ciudad, la revisión (si existe), el enlace a Google Maps, un botón que busca supermercados cercanos en Google Maps y una imagen satelital con círculos de 500 m y 1 km y los supermercados de OSM. La imagen se puede cambiar por el mapa de supermercados faltantes.
- **Confiabilidad del modelo.** Métricas de la prueba final (el 20% de los bloques de 3 km que el modelo nunca vio): D² de 0,40 [0,32–0,48], 57% de los supermercados en el 5% de celdas mejor puntuadas y 42% de celdas con supermercado en el 1% mejor puntuado, contra 2,3% al azar. Incluye la importancia de las variables, cómo se validó y los resultados por ciudad. Los números se leen de `resultados/modelo/`.
- **Metodología y limitaciones.** Qué son los supermercados faltantes, el puntaje de idoneidad y las zonas candidatas, y qué no ve el modelo. "Indica dónde mirar, no dónde invertir."

## Decisiones de diseño

| Decisión | Motivo |
| --- | --- |
| Streamlit + pydeck | Corre en Python con los mismos archivos del pipeline y el mapa aguanta las 25 mil celdas |
| "Supermercados faltantes (1 km)" en vez de "brecha" | Se entiende sin explicación para un equipo de expansión; en la pestaña 5 se aclara que es respecto de lo esperado |
| Escala divergente recortada en ±3 | Los valores van de −12 a +12; sin recorte, unos pocos extremos dejan el resto del mapa de un solo color |
| Candidatas recalculadas con `elegir_candidatas` | El dashboard y el README dan exactamente las mismas zonas con las reglas por defecto |
| Totales del encabezado desde la grilla completa | Santiago tiene 524 supermercados; 520 están en celdas habitables y 4 quedan fuera del filtro. El dato se aclara bajo el indicador |
| Distancia al supermercado como aproximada (≈) y redondeada a 50 m | Se mide entre centros de celda, así que solo toma algunos valores (559, 750, 791 m…); mostrarla redondeada evita una precisión que no tiene |
| Revisión en Google Maps solo cuando existe el archivo | Una columna con "Sin revisar" en todas las zonas no aporta información. La revisión de las 30 zonas por defecto está en `resultados/modelo/revision_candidatas.csv`; si se cambian los criterios, las zonas nuevas aparecen como "Sin revisar" |
| Imagen satelital armada en Python (`dashboard/satelital.py`) con las teselas de Esri World Imagery | pydeck no dibuja teselas de imagen sin JavaScript propio. La imagen se descarga una vez por zona y queda en caché; necesita internet y, sin conexión, la ficha muestra el mapa de faltantes. Esri pide citar la fuente, que aparece bajo la imagen |
| Selector de color en su propia fila y enlace a Google Maps junto a la comuna | Con pantallas de 1280 px de ancho el selector se cortaba y el enlace quedaba fuera de la tabla visible |
| Pestañas con `key` | La pestaña elegida queda guardada en la sesión, así que al cambiar la zona, la vista, la ciudad o un filtro la página sigue en la misma pestaña |
| Métricas de confiabilidad leídas de los CSV | Si se reentrena el modelo, la pestaña se actualiza sola |
