"""ETL del tabulado de MERCADO LABORAL de la ENEMDU (INEC) a panel
ANUAL × PROVINCIA × INDICADOR (formato largo).

El tabulado "2. Territorio.csv" trae los indicadores laborales por
desagregación geográfica (serie anual 2018-2025, sin 2020 por la pandemia).
Se conservan solo las 24 PROVINCIAS (alineadas con los nombres del SRI) más
el agregado Nacional, para usarlas como COVARIABLES ESTRUCTURALES de demanda
por provincia (empleo adecuado, desempleo, informalidad, etc.).

Uso:
    python -m src.extract_enemdu
"""
from __future__ import annotations

import csv
import logging
import unicodedata
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "Encuestas" / "00 ENEMDU_Anual_2025_Tabulados_Mercado_Laboral_CSV" / "2. Territorio.csv"
OUT_CSV = BASE / "data" / "enemdu_laboral_provincia.csv"
OUT_PARQUET = BASE / "data" / "enemdu_laboral_provincia.parquet"

# Nombres canónicos del SRI (clave de cruce). ENEMDU -> SRI cuando difieren.
MAP_SRI = {
    "SANTO DOMINGO": "SANTO DOMINGO DE LOS TSACHILAS",
}
# las 24 provincias tal como aparecen en ENEMDU (normalizadas)
PROVINCIAS_ENEMDU = {
    "AZUAY", "BOLIVAR", "CAÑAR", "CARCHI", "COTOPAXI", "CHIMBORAZO", "EL ORO",
    "ESMERALDAS", "GUAYAS", "IMBABURA", "LOJA", "LOS RIOS", "MANABI",
    "MORONA SANTIAGO", "NAPO", "PASTAZA", "PICHINCHA", "TUNGURAHUA",
    "ZAMORA CHINCHIPE", "GALAPAGOS", "SUCUMBIOS", "ORELLANA", "SANTO DOMINGO",
    "SANTA ELENA",
}


def norm_prov(s) -> str:
    """Mayúsculas, sin tildes, CONSERVANDO la Ñ (como en el SRI)."""
    s = str(s).strip().replace("ñ", "\x01").replace("Ñ", "\x01")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return s.upper().replace("\x01", "Ñ")


def _val(x):
    v = str(x).strip().replace("%", "").replace(",", ".")
    if v in ("", "-", "..."):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def main() -> None:
    rows = list(csv.reader(open(SRC, encoding="latin-1"), delimiter=";"))
    # fila de etiquetas de columna: la que contiene 'Total' y 'Urbano'
    lbl_i = next(i for i, r in enumerate(rows)
                 if "Total" in r and "Urbano" in r)
    labels = rows[lbl_i]

    # columnas de provincia: etiqueta normalizada en el set de provincias
    prov_cols = {}
    for j, lab in enumerate(labels):
        n = norm_prov(lab)
        if n in PROVINCIAS_ENEMDU:
            prov_cols[j] = MAP_SRI.get(n, n)
    # columna 'Total' nacional (primera ocurrencia)
    nac_col = labels.index("Total")

    registros = []
    for r in rows[lbl_i + 1:]:
        if not r or not str(r[0]).strip().isdigit():
            continue
        anio = int(str(r[0]).strip())
        indicador = str(r[1]).strip()
        if not indicador:
            continue
        # nacional
        if nac_col < len(r):
            v = _val(r[nac_col])
            if v is not None:
                registros.append((anio, "NACIONAL", indicador, v))
        # provincias
        for j, prov in prov_cols.items():
            if j < len(r):
                v = _val(r[j])
                if v is not None:
                    registros.append((anio, prov, indicador, v))

    df = pd.DataFrame(registros, columns=["anio", "provincia", "indicador", "valor_pct"])
    df = df.sort_values(["anio", "provincia", "indicador"]).reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    try:
        df.to_parquet(OUT_PARQUET, index=False)
    except Exception as e:  # noqa: BLE001
        log.warning("Parquet falló (%s); solo CSV", e)

    provs = sorted(p for p in df.provincia.unique() if p != "NACIONAL")
    log.info("ENEMDU laboral: %d filas | años %s | %d provincias | %d indicadores",
             len(df), sorted(df.anio.unique()), len(provs), df.indicador.nunique())
    log.info("Indicadores: %s", sorted(df.indicador.unique()))
    print("\n-> " + str(OUT_PARQUET))
    print(df[df.provincia.isin(["NACIONAL", "PICHINCHA", "GUAYAS"])]
          .pivot_table(index=["provincia", "indicador"], columns="anio", values="valor_pct")
          .to_string())


if __name__ == "__main__":
    main()
