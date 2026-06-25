"""ETL de Cartera (colocaciones) y Depósitos (captaciones) de la banca privada
a nivel PROVINCIAL y mensual, desde los reportes "CapCol" de la Superintendencia
de Bancos (mejor granularidad que los boletines de balance, que eran nacionales).

Entrada: carpeta `bancos/<anio>/{Cartera,Depositos}/*.xlsx` (descargados a mano).
- Cartera: un archivo por segmento (CONSUMO, PRODUCTIVO, VIVIENDA, MICROCREDITO,
  EDUCATIVO). Cada archivo trae una hoja BASE plana con columnas
  FECHA, ENTIDAD, PROVINCIA, CANTON, POR VENCER, NO DEVENGA, VENCIDA, TOTAL SALDO.
- Depósitos: un archivo con hoja BASE plana
  FECHA, ENTIDAD, REGION, PROVINCIA, CANTON, CUENTA, TIPO DE DEPOSITO,
  NUMERO DE CUENTAS, NUMERO DE CLIENTES, SALDO.

Criterio (instrucción): NO se reconstruye ningún total a partir de sus partes; se
usan los valores ya dados (TOTAL SALDO en cartera, SALDO en depósitos). La fuente
viene por banco x cantón, así que para el nivel provincial se CONSOLIDAN esos
valores dados por provincia y mes, y se valida el cuadre.

Salida (formato largo): `data/capcol_provincial_mensual.parquet`
    periodo, provincia, metrica, valor_usd
con metrica ∈ {cartera_<segmento>, cartera_total, deposito_total}.

Uso:
    python -m src.extract_capcol_provincial
"""
from __future__ import annotations

import logging
import unicodedata
from datetime import datetime
from pathlib import Path

import openpyxl
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
SRC_DIR = BASE / "bancos"
OUT_PARQUET = BASE / "data" / "capcol_provincial_mensual.parquet"
OUT_CSV = BASE / "data" / "capcol_provincial_mensual.csv"

ANIO_MIN = 2021
CUADRE_TOL = 1.0  # USD: tolerancia para TOTAL SALDO vs suma de componentes

# Alinea los nombres de provincia con el panel de ventas (F104): este conserva la ñ
# de CAÑAR y usa 'ND' para la zona no delimitada; norm() quita acentos, así que
# remapeamos esos dos casos para que el cruce posterior por provincia cuadre.
PROV_REMAP = {"CANAR": "CAÑAR", "ZONA NO DELIMITADA": "ND"}


def prov_norm(x) -> str:
    n = norm(x)
    return PROV_REMAP.get(n, n)


def norm(s) -> str:
    s = str(s) if s is not None else ""
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return s.strip().upper()


def _num(x):
    if x is None or (isinstance(x, str) and x.strip() in ("", "-", "null")):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def _periodo(x):
    """FECHA (datetime o str) -> 'YYYY-MM'."""
    if isinstance(x, datetime):
        return f"{x.year}-{x.month:02d}", x.year
    s = str(x)
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            d = datetime.strptime(s.split(" ")[0], fmt)
            return f"{d.year}-{d.month:02d}", d.year
        except ValueError:
            continue
    return None, None


def hoja_base(wb) -> str:
    cand = [s for s in wb.sheetnames if norm(s).startswith("BASE")]
    if cand:
        return cand[0]
    raise ValueError(f"sin hoja BASE en {wb.sheetnames}")


def leer_base(path: Path) -> pd.DataFrame:
    """Lee la hoja BASE y devuelve un DataFrame con columnas normalizadas por nombre."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[hoja_base(wb)]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    # fila de encabezado: la primera que contenga FECHA y PROVINCIA
    hdr_i = None
    for i, r in enumerate(rows[:15]):
        cells = {norm(c) for c in r if c is not None}
        if "FECHA" in cells and "PROVINCIA" in cells:
            hdr_i = i
            break
    if hdr_i is None:
        raise ValueError(f"sin encabezado FECHA/PROVINCIA en {path.name}")

    header = [norm(c) for c in rows[hdr_i]]
    data = rows[hdr_i + 1:]
    df = pd.DataFrame(data, columns=[h or f"c{j}" for j, h in enumerate(header)])
    return df


def col(df: pd.DataFrame, *keys: str) -> str:
    """Primera columna cuyo nombre contiene TODOS los keys (normalizados)."""
    for c in df.columns:
        if all(k in c for k in keys):
            return c
    raise KeyError(f"columna {keys} no encontrada en {list(df.columns)}")


def procesar_cartera(path: Path, segmento: str) -> tuple[pd.DataFrame, dict]:
    df = leer_base(path)
    c_fec, c_prov = col(df, "FECHA"), col(df, "PROVINCIA")
    c_tot = col(df, "TOTAL", "SALDO")
    c_pv, c_nd, c_ven = col(df, "VENCER"), col(df, "DEVENGA"), col(df, "VENCIDA")

    df = df[df[c_prov].notna() & ~df[c_prov].astype(str).map(norm).str.startswith("TOTAL")].copy()
    df["cartera"] = df[c_tot].map(_num)
    df = df[df["cartera"].notna()].copy()
    # mora = cartera improductiva = NO DEVENGA + VENCIDA (montos ya dados; es el
    # numerador de la propia morosidad del archivo). No se recalcula ningun ratio.
    df["mora"] = df[c_nd].map(_num).fillna(0) + df[c_ven].map(_num).fillna(0)
    per = df[c_fec].map(_periodo)
    df["periodo"] = per.map(lambda t: t[0])
    df["anio"] = per.map(lambda t: t[1])
    df["provincia"] = df[c_prov].map(prov_norm)
    df = df[df["anio"].notna() & (df["anio"] >= ANIO_MIN)].copy()

    # cuadre: TOTAL SALDO == POR VENCER + NO DEVENGA + VENCIDA (valores ya dados)
    comp = df[c_pv].map(_num).fillna(0) + df["mora"]
    desc = (df["cartera"] - comp).abs()
    cuadre = {"segmento": segmento, "filas": len(df),
              "descuadres_>tol": int((desc > CUADRE_TOL).sum()),
              "desc_max_usd": round(float(desc.max()) if len(desc) else 0.0, 2)}

    g = df.groupby(["periodo", "provincia"], as_index=False)[["cartera", "mora"]].sum()
    seg = segmento.lower()
    out = pd.concat([
        g.assign(metrica=f"cartera_{seg}").rename(columns={"cartera": "valor_usd"})[
            ["periodo", "provincia", "metrica", "valor_usd"]],
        g.assign(metrica=f"mora_{seg}").rename(columns={"mora": "valor_usd"})[
            ["periodo", "provincia", "metrica", "valor_usd"]],
    ], ignore_index=True)
    return out, cuadre


def procesar_depositos(path: Path) -> pd.DataFrame:
    df = leer_base(path)
    c_fec, c_prov, c_saldo = col(df, "FECHA"), col(df, "PROVINCIA"), None
    # SALDO exacto (no NUMERO DE ...)
    for c in df.columns:
        if c == "SALDO":
            c_saldo = c
            break
    if c_saldo is None:
        c_saldo = col(df, "SALDO")

    df = df[df[c_prov].notna() & ~df[c_prov].astype(str).map(norm).str.startswith("TOTAL")].copy()
    df["valor_usd"] = df[c_saldo].map(_num)
    df = df[df["valor_usd"].notna()].copy()
    per = df[c_fec].map(_periodo)
    df["periodo"] = per.map(lambda t: t[0])
    df["anio"] = per.map(lambda t: t[1])
    df["provincia"] = df[c_prov].map(prov_norm)
    df = df[df["anio"].notna() & (df["anio"] >= ANIO_MIN)].copy()

    out = (df.groupby(["periodo", "provincia"], as_index=False)["valor_usd"].sum())
    out["metrica"] = "deposito_total"
    return out[["periodo", "provincia", "metrica", "valor_usd"]]


def _xlsx(subdir: str) -> list[Path]:
    """Archivos .xlsx reales, ignorando temporales de Excel (~$) y AppleDouble (._)."""
    return sorted(p for p in SRC_DIR.glob(f"*/{subdir}/*.xlsx")
                  if not p.name.startswith(("~$", "._")))


def main() -> None:
    frames, cuadres = [], []

    for f in _xlsx("Cartera"):
        seg = norm(f.stem).replace("COLOCACIONES BANCA PRIVADA", "")
        seg = "".join(ch for ch in seg if ch.isalpha())  # CONSUMO, PRODUCTIVO, ...
        # quita sufijos numericos de anio/mes ya removidos por isalpha
        for s in ("CONSUMO", "PRODUCTIVO", "VIVIENDA", "MICROCREDITO", "EDUCATIVO"):
            if s in seg:
                seg = s
                break
        out, cu = procesar_cartera(f, seg)
        frames.append(out)
        cuadres.append(cu)
        log.info("Cartera %-12s %s  filas_prov=%d", seg, f.parent.parent.name, len(out))

    for f in _xlsx("Depositos"):
        out = procesar_depositos(f)
        frames.append(out)
        log.info("Depositos %s  filas_prov=%d", f.parent.parent.name, len(out))

    full = pd.concat(frames, ignore_index=True)

    # *_total = suma de los 5 segmentos por destino (definicional)
    for pref in ("cartera_", "mora_"):
        sub = full[full["metrica"].str.startswith(pref)]
        tot = sub.groupby(["periodo", "provincia"], as_index=False)["valor_usd"].sum()
        tot["metrica"] = f"{pref}total"
        full = pd.concat([full, tot[["periodo", "provincia", "metrica", "valor_usd"]]],
                         ignore_index=True)

    full = full.sort_values(["periodo", "provincia", "metrica"]).reset_index(drop=True)

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT_PARQUET, index=False)
    full.to_csv(OUT_CSV, index=False)

    # ---- reporte / cuadre ----
    print("\n=== CUADRE cartera (TOTAL SALDO vs POR VENCER+NO DEVENGA+VENCIDA) ===")
    print(pd.DataFrame(cuadres).to_string(index=False))

    print("\n=== Parquet provincial ===")
    print(f"-> {OUT_PARQUET}")
    print(f"filas: {len(full):,} | periodos: {full.periodo.min()} -> {full.periodo.max()} "
          f"({full.periodo.nunique()} meses) | provincias: {full.provincia.nunique()}")
    print("\nmetricas:", sorted(full.metrica.unique().tolist()))
    print("\nValor total nacional por metrica (suma provincias, ultimo mes):")
    ult = full[full.periodo == full.periodo.max()]
    print((ult.groupby("metrica")["valor_usd"].sum() / 1e6).round(1).to_string())
    print("\nMuestra:")
    print(full.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
