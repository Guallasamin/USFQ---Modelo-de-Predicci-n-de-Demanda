"""Extracción del Formulario 104 (cubo D104) a frecuencia MENSUAL, cruzando
UBICACION (Provincia) x ANIO/MES FISCAL x ACTIVIDAD ECONOMICA (CIIU detallado),
con las medidas VENTAS LOCALES GRAVADAS (411) y VENTAS LOCALES 0% (413).

El nivel MES FISCAL devuelve el mes en `value` y el año en
`properties.uniquename` ([ANIO FISCAL].[AAAA].[M]); se parsean ambos.

Uso:
    python -m src.extract
"""
from __future__ import annotations

import json
import logging
import os
import re
import uuid
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from .client import SaikuClient, SaikuConfig, level_selection, member_selection

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
CATALOG_PATH = BASE / "data" / "catalog.json"
OUT_CSV = BASE / "data" / "f104_ventas_mensual.csv"
OUT_PARQUET = BASE / "data" / "f104_ventas_mensual.parquet"

CUBE = "D104"

MEASURES = [
    "[Measures].[VENTAS LOCALES GRAVADAS (411)]",
    "[Measures].[VENTAS LOCALES 0% (413)]",
]
MEASURE_COLS = ["VENTAS LOCALES GRAVADAS (411)", "VENTAS LOCALES 0% (413)"]

# Ejes en ROWS: (dimensión, hierarchy, nivel, modo)
#   modo "value" -> se usa el value de la celda
#   modo "time"  -> se parsea properties.uniquename ([ANIO FISCAL].[AAAA].[M])
ROW_AXES = [
    ("UBICACION GEOGRAFICA", "[UBICACION GEOGRAFICA]", "[UBICACION GEOGRAFICA].[PROVINCIA]", "value"),
    ("ANIO FISCAL", "[ANIO FISCAL]", "[ANIO FISCAL].[MES FISCAL]", "time"),
    ("ACTIVIDAD ECONOMICA", "[ACTIVIDAD ECONOMICA]", "[ACTIVIDAD ECONOMICA].[CODIGO_OPERA_ACTIVIDAD_ECO]", "value"),
]

_TIME_RE = re.compile(r"\[ANIO FISCAL\]\.\[(\d+)\]\.\[(\d+)\]")


def find_cube(catalog: dict, cube_name: str) -> dict:
    for c in catalog.get("cubes", []):
        if c.get("cube") == cube_name:
            return c
    raise SystemExit(f"No se encontró el cubo '{cube_name}' en {CATALOG_PATH}")


def _num(s):
    if s in (None, "", "null"):
        return None
    try:
        return float(str(s).replace(",", ""))
    except (TypeError, ValueError):
        return s


def _cell_uniquename(cell: dict) -> str | None:
    return (cell.get("properties") or {}).get("uniquename")


def cellset_to_df(cellset: dict) -> pd.DataFrame:
    rows = cellset.get("cellset") or []
    if not rows:
        log.warning("cellset vacío; guardando respuesta cruda en data/raw_response.json")
        (BASE / "data" / "raw_response.json").write_text(json.dumps(cellset, ensure_ascii=False, indent=2), encoding="utf-8")
        return pd.DataFrame()

    n_axes = len(ROW_AXES)
    n_meas = len(MEASURES)
    provincia, anio, mes, actividad = [], [], [], []
    measure_vals = [[] for _ in range(n_meas)]

    for row in rows[1:]:  # rows[0] es el encabezado
        if not row:
            continue
        for i, (_, _, _, mode) in enumerate(ROW_AXES):
            cell = row[i]
            val = cell.get("value")
            if mode == "time":
                m = _TIME_RE.search(_cell_uniquename(cell) or "")
                anio.append(m.group(1) if m else None)
                mes.append(int(m.group(2)) if m else None)
            elif i == 0:
                provincia.append(None if val in ("null", "") else val)
            else:
                actividad.append(None if val in ("null", "") else val)
        for k in range(n_meas):
            cell = row[n_axes + k]
            measure_vals[k].append(_num((cell.get("properties") or {}).get("raw", cell.get("value"))))

    df = pd.DataFrame({
        "provincia": provincia,
        "anio_fiscal": anio,
        "mes_fiscal": mes,
        "actividad": actividad,
    })
    # Forward-fill de las celdas de eje repetidas (formato flattened)
    df[["provincia", "anio_fiscal", "mes_fiscal"]] = df[["provincia", "anio_fiscal", "mes_fiscal"]].ffill()
    df["mes_fiscal"] = df["mes_fiscal"].astype("Int64")
    df["periodo"] = df["anio_fiscal"].astype(str) + "-" + df["mes_fiscal"].astype(str).str.zfill(2)
    for k, col in enumerate(MEASURE_COLS):
        df[col] = measure_vals[k]
    return df[["provincia", "anio_fiscal", "mes_fiscal", "periodo", "actividad", *MEASURE_COLS]]


def main() -> None:
    load_dotenv()
    if not CATALOG_PATH.exists():
        raise SystemExit("Falta data/catalog.json. Corre primero: python -m src.discover")
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cube = find_cube(catalog, CUBE)
    log.info("Cubo objetivo: %s / %s / %s (frecuencia MENSUAL)", cube["connection"], cube["schema"], cube["cube"])

    cfg = SaikuConfig(
        base_url=os.environ.get("SAIKU_BASE_URL", "").rstrip("/"),
        user=os.environ.get("SAIKU_USER", "admin"),
        password=os.environ.get("SAIKU_PASSWORD", "admin"),
        timeout=600,
    )
    client = SaikuClient(cfg)
    client.login()

    qname = "f104m_" + uuid.uuid4().hex[:8]
    client.create_query(qname, cube["connection"], cube["catalog"], cube["schema"], cube["cube"])

    client.add_dimension(qname, "COLUMNS", "Measures")
    client.set_selections(qname, "COLUMNS", "Measures", [member_selection("[Measures]", m) for m in MEASURES])

    for dim, hier, level, _ in ROW_AXES:
        client.add_dimension(qname, "ROWS", dim)
        client.set_selections(qname, "ROWS", dim, [level_selection(hier, level)])

    log.info("MDX:\n%s", client.get_mdx(qname))
    log.info("Ejecutando (grilla mensual ~1.3M filas, puede tardar)...")
    cellset = client.result_flattened(qname)
    if cellset.get("error"):
        log.error("Saiku error: %s", cellset["error"])
    df = cellset_to_df(cellset)
    log.info("Filas extraídas: %d", len(df))

    client.delete_query(qname)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    try:
        df.to_parquet(OUT_PARQUET, index=False)
    except Exception as e:
        log.warning("Parquet falló (%s); solo CSV disponible", e)

    print("\n-> " + str(OUT_PARQUET))
    print(df.head(15).to_string())


if __name__ == "__main__":
    main()
