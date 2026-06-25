"""ETL de VIIRS luces nocturnas (NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG) por
provincia de Ecuador × mes, vía Google Earth Engine.

- Colección: `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` (banda `avg_rad`,
  cloud-free + stray-light corrected, ~500 m, mensual desde 2014).
- Polígonos: `FAO/GAUL/2015/level1` filtrado a Ecuador (24 provincias + zona no
  delimitada). Se alinean los nombres al estándar SRI/ENEMDU.
- Para cada imagen mensual se calcula `reduceRegions(mean)` por provincia.
- Como el panel completo (76 meses × ~24 provincias) puede chocar con el
  límite de `getInfo`, se baja **por año**.

Salidas:
    data/viirs_provincia_mensual.{csv,parquet}

Uso:
    SSL_CERT_FILE=$(.venv/bin/python -c "import certifi;print(certifi.where())") \
    python -m src.extract_viirs_gee
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import certifi
import pandas as pd

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import ee  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
OUT_CSV = BASE / "data" / "viirs_provincia_mensual.csv"
OUT_PARQUET = BASE / "data" / "viirs_provincia_mensual.parquet"

PROYECTO_GCP = "logical-hallway-395303"
COLECCION = "NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG"
BANDA = "avg_rad"
ESCALA_M = 500  # nativa de VIIRS DNB
FECHA_INI = "2020-01-01"
FECHA_FIN = "2026-05-01"

# Alineación de nombres GAUL → SRI/ENEMDU (mayúsculas, sin tildes excepto Ñ
# que SRI sí conserva; "TSACHILAS" sin tilde para coincidir con f104).
GAUL_A_SRI = {
    "Azuay": "AZUAY",
    "Bolivar": "BOLIVAR",
    "Cañar": "CAÑAR",
    "Canar": "CAÑAR",
    "Carchi": "CARCHI",
    "Chimborazo": "CHIMBORAZO",
    "Cotopaxi": "COTOPAXI",
    "El Oro": "EL ORO",
    "Esmeraldas": "ESMERALDAS",
    "Galapagos": "GALAPAGOS",
    "Guayas": "GUAYAS",
    "Imbabura": "IMBABURA",
    "Loja": "LOJA",
    "Los Rios": "LOS RIOS",
    "Manabi": "MANABI",
    "Morona-Santiago": "MORONA SANTIAGO",
    "Morona Santiago": "MORONA SANTIAGO",
    "Napo": "NAPO",
    "Orellana": "ORELLANA",
    "Pastaza": "PASTAZA",
    "Pichincha": "PICHINCHA",
    "Santa Elena": "SANTA ELENA",
    "Santo Domingo de los Tsachilas": "SANTO DOMINGO DE LOS TSACHILAS",
    "Santo Domingo de los Tsáchilas": "SANTO DOMINGO DE LOS TSACHILAS",
    "Sucumbios": "SUCUMBIOS",
    "Sucumbíos": "SUCUMBIOS",
    "Tungurahua": "TUNGURAHUA",
    "Zamora-Chinchipe": "ZAMORA CHINCHIPE",
    "Zamora Chinchipe": "ZAMORA CHINCHIPE",
    "Zonas No Delimitadas": None,  # se descarta
}


def _provincias_ee() -> ee.FeatureCollection:
    """FeatureCollection de provincias ecuatorianas (GAUL 2015 nivel 1)."""
    return (
        ee.FeatureCollection("FAO/GAUL/2015/level1")
        .filter(ee.Filter.eq("ADM0_NAME", "Ecuador"))
    )


def _zonal_mensual(img: ee.Image, provincias: ee.FeatureCollection) -> ee.FeatureCollection:
    fecha = img.date().format("YYYY-MM-dd")
    fc = img.select(BANDA).reduceRegions(
        collection=provincias,
        reducer=ee.Reducer.mean().setOutputs([BANDA]),
        scale=ESCALA_M,
    )
    return fc.map(lambda f: f.set({"periodo": fecha}))


def _por_año(año: int, provincias: ee.FeatureCollection) -> pd.DataFrame:
    ini = f"{año}-01-01"
    fin = f"{año + 1}-01-01"
    col = (
        ee.ImageCollection(COLECCION)
        .filterDate(ini, fin)
        .select(BANDA)
    )
    fc_anual = col.map(lambda img: _zonal_mensual(img, provincias)).flatten()
    fc_anual = fc_anual.select(["ADM1_NAME", "periodo", BANDA], retainGeometry=False)
    info = fc_anual.getInfo()
    filas = [f["properties"] for f in info["features"]]
    return pd.DataFrame(filas)


def main() -> None:
    log.info("Inicializando GEE con proyecto %s", PROYECTO_GCP)
    ee.Initialize(project=PROYECTO_GCP)

    provincias = _provincias_ee()
    n = provincias.size().getInfo()
    nombres = provincias.aggregate_array("ADM1_NAME").getInfo()
    log.info("Provincias en GAUL/Ecuador: %d → %s", n, sorted(nombres))

    años = list(range(int(FECHA_INI[:4]), int(FECHA_FIN[:4]) + 1))
    bloques: list[pd.DataFrame] = []
    for año in años:
        log.info("Bajando VIIRS %d ...", año)
        df = _por_año(año, provincias)
        log.info("  %d filas", len(df))
        bloques.append(df)

    out = pd.concat(bloques, ignore_index=True)
    out["periodo"] = pd.to_datetime(out["periodo"]).dt.to_period("M").dt.to_timestamp()
    out["provincia"] = out["ADM1_NAME"].map(GAUL_A_SRI)
    desconocidas = set(out.loc[out["provincia"].isna(), "ADM1_NAME"].unique())
    if desconocidas:
        log.warning("Provincias GAUL sin mapeo (se descartan): %s", desconocidas)
    out = out.dropna(subset=["provincia"]).copy()
    out = out.rename(columns={BANDA: "radiance_mean"})
    out = out[["provincia", "periodo", "radiance_mean"]].sort_values(
        ["provincia", "periodo"]
    ).reset_index(drop=True)

    out.to_csv(OUT_CSV, index=False)
    out.to_parquet(OUT_PARQUET, index=False)
    log.info(
        "VIIRS: %d filas, %d provincias, %d meses → %s",
        len(out), out["provincia"].nunique(), out["periodo"].nunique(), OUT_CSV.name,
    )


if __name__ == "__main__":
    main()
