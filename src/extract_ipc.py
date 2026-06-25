"""ETL del IPC General Nacional (INEC) a serie MENSUAL larga.

Lee la serie histórica (matriz año×mes, base 2014=100), la derrite a
(periodo, anio, mes, ipc_indice) y le añade la variación mensual y anual.
Es el DEFLACTOR para convertir las ventas del SRI y el crédito bancario
(nominales) a términos REALES.

Uso:
    python -m src.extract_ipc
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
IPC_DIR = BASE / "IPC" / "SERIE HISTORICA IPC_04_2026"
INDICE_CSV = IPC_DIR / "1. ÍNDICE.csv"
OUT_CSV = BASE / "data" / "ipc_mensual.csv"
OUT_PARQUET = BASE / "data" / "ipc_mensual.parquet"

MES_NUM = {
    "ENERO": 1, "FEBRERO": 2, "MARZO": 3, "ABRIL": 4, "MAYO": 5, "JUNIO": 6,
    "JULIO": 7, "AGOSTO": 8, "SEPTIEMBRE": 9, "OCTUBRE": 10, "NOVIEMBRE": 11,
    "DICIEMBRE": 12,
}


def _leer_matriz(path: Path) -> pd.DataFrame:
    """Lee la matriz año×mes y la derrite a (anio, mes, valor)."""
    rows = list(csv.reader(open(path, encoding="latin-1")))
    # fila de encabezado de meses: la que contiene 'Enero'
    hdr_i = next(i for i, r in enumerate(rows)
                 if any(str(c).strip().upper() == "ENERO" for c in r))
    meses = {j: MES_NUM[str(c).strip().upper()]
             for j, c in enumerate(rows[hdr_i]) if str(c).strip().upper() in MES_NUM}
    registros = []
    for r in rows[hdr_i + 1:]:
        if not r or not str(r[0]).strip().isdigit():
            continue
        anio = int(str(r[0]).strip())
        for j, mes in meses.items():
            if j >= len(r):
                continue
            v = str(r[j]).strip().replace(",", "")
            if v in ("", "-"):
                continue
            try:
                registros.append((anio, mes, float(v)))
            except ValueError:
                continue
    return pd.DataFrame(registros, columns=["anio", "mes", "ipc_indice"])


def main() -> None:
    df = _leer_matriz(INDICE_CSV)
    df = df.sort_values(["anio", "mes"]).reset_index(drop=True)
    df["periodo"] = df["anio"].astype(str) + "-" + df["mes"].astype(str).str.zfill(2)

    # variaciones
    df["ipc_var_mensual"] = df["ipc_indice"].pct_change() * 100
    df["ipc_var_anual"] = df["ipc_indice"].pct_change(periods=12) * 100

    df = df[["periodo", "anio", "mes", "ipc_indice", "ipc_var_mensual", "ipc_var_anual"]]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    try:
        df.to_parquet(OUT_PARQUET, index=False)
    except Exception as e:  # noqa: BLE001
        log.warning("Parquet falló (%s); solo CSV", e)

    log.info("IPC: %d meses, %s -> %s (base 2014=100)",
             len(df), df.periodo.min(), df.periodo.max())
    log.info("Último índice: %s = %.2f | var anual = %.2f%%",
             df.periodo.iloc[-1], df.ipc_indice.iloc[-1], df.ipc_var_anual.iloc[-1])
    print("\n-> " + str(OUT_PARQUET))
    # ventana relevante para el modelo
    print(df[df.anio >= 2018].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
