"""Diagnóstico de las fuentes externas (Google Trends + VIIRS).

Imprime un reporte legible sobre cobertura, valores extremos, missingness,
estacionalidad y correlación con la demanda real (SRI F104 deflactada por IPC).
No produce CSVs — solo stdout para inspección humana.

Uso:
    python -m src.diagnostico_trends_viirs
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"

TRENDS_NAC = DATA / "google_trends_nacional_mensual.parquet"
TRENDS_PROV = DATA / "google_trends_provincia_mensual.parquet"
VIIRS_PROV = DATA / "viirs_provincia_mensual.parquet"
F104 = DATA / "f104_ventas_mensual.parquet"
IPC = DATA / "ipc_mensual.parquet"


def _seccion(titulo: str) -> None:
    print(f"\n{'=' * 78}\n {titulo}\n{'=' * 78}")


def _sub(titulo: str) -> None:
    print(f"\n--- {titulo} ---")


def _cargar_demanda_real() -> pd.DataFrame:
    """Construye demanda real provincia×mes = (411+413) / IPC * 100, en USD reales."""
    f = pd.read_parquet(F104)
    f["periodo"] = pd.to_datetime(f["periodo"])
    f = f.rename(columns={
        "VENTAS LOCALES GRAVADAS (411)": "ventas_411",
        "VENTAS LOCALES 0% (413)": "ventas_413",
    })
    g = f.groupby(["provincia", "periodo"], as_index=False).agg(
        ventas_411=("ventas_411", "sum"),
        ventas_413=("ventas_413", "sum"),
    )
    g["ventas_nom"] = g["ventas_411"].fillna(0) + g["ventas_413"].fillna(0)
    ipc = pd.read_parquet(IPC)[["periodo", "ipc_indice"]].copy()
    ipc["periodo"] = pd.to_datetime(ipc["periodo"])
    g = g.merge(ipc, on="periodo", how="left")
    g["ventas_real"] = g["ventas_nom"] / g["ipc_indice"] * 100
    return g[["provincia", "periodo", "ventas_nom", "ventas_real"]]


def diagnostico_trends_nacional() -> pd.DataFrame:
    _seccion("GOOGLE TRENDS — NACIONAL")
    if not TRENDS_NAC.exists():
        print("(falta) ", TRENDS_NAC)
        return pd.DataFrame()
    df = pd.read_parquet(TRENDS_NAC)
    df["periodo"] = pd.to_datetime(df["periodo"])
    df = df.sort_values("periodo").set_index("periodo")
    print(f"shape: {df.shape}   ventana: {df.index.min().date()} → {df.index.max().date()}")
    print(f"meses únicos: {df.index.nunique()}   faltantes en el rango: "
          f"{pd.date_range(df.index.min(), df.index.max(), freq='MS').difference(df.index).size}")
    _sub("describe (mín, mediana, máx, std)")
    desc = df.describe().T[["min", "50%", "max", "std", "mean"]].round(1)
    print(desc.to_string())
    _sub("% de ceros y % de saturación en 100")
    pct = pd.DataFrame({
        "pct_cero": (df == 0).mean().mul(100).round(1),
        "pct_100": (df == 100).mean().mul(100).round(1),
        "pct_nan": df.isna().mean().mul(100).round(1),
    })
    print(pct.to_string())
    _sub("estacionalidad — promedio por mes del año (top y bottom 3 features)")
    df_m = df.copy()
    df_m["mes"] = df_m.index.month
    for col in df.columns:
        season = df_m.groupby("mes")[col].mean().round(1)
        amp = season.max() - season.min()
        pico = season.idxmax()
        valle = season.idxmin()
        print(f"  {col:42s}  amplitud={amp:5.1f}  pico=m{pico:02d}  valle=m{valle:02d}")
    return df


def diagnostico_trends_provincial() -> pd.DataFrame:
    _seccion("GOOGLE TRENDS — PROVINCIAL")
    if not TRENDS_PROV.exists():
        print("(falta) ", TRENDS_PROV)
        return pd.DataFrame()
    df = pd.read_parquet(TRENDS_PROV)
    df["periodo"] = pd.to_datetime(df["periodo"])
    kws = [c for c in df.columns if c not in ("provincia_iso", "provincia", "periodo")]
    print(f"shape: {df.shape}   provincias: {df['provincia'].nunique()}   "
          f"meses: {df['periodo'].nunique()}   keywords: {kws}")
    _sub("cobertura por provincia: # meses con dato no-cero por keyword")
    cob = df.groupby("provincia").apply(
        lambda g: (g[kws] > 0).sum(), include_groups=False
    )
    print(cob.to_string())
    _sub("share de ceros agregado por keyword")
    for k in kws:
        z = (df[k] == 0).mean() * 100
        print(f"  {k:15s}  ceros={z:5.1f}%   media={df[k].mean():5.1f}   "
              f"std={df[k].std():5.1f}")
    return df


def diagnostico_viirs() -> pd.DataFrame:
    _seccion("VIIRS — LUCES NOCTURNAS (PROVINCIAL)")
    if not VIIRS_PROV.exists():
        print(f"(pendiente) {VIIRS_PROV} — corre src/extract_viirs_gee.py cuando GEE esté autenticado")
        return pd.DataFrame()
    df = pd.read_parquet(VIIRS_PROV)
    df["periodo"] = pd.to_datetime(df["periodo"])
    print(f"shape: {df.shape}   provincias: {df['provincia'].nunique()}   "
          f"meses: {df['periodo'].nunique()}")
    print(f"ventana: {df['periodo'].min().date()} → {df['periodo'].max().date()}")
    _sub("missingness por provincia")
    nulls = df.groupby("provincia")["radiance_mean"].apply(lambda s: s.isna().mean() * 100).round(1)
    print(nulls.to_string())
    _sub("describe radiance_mean (todas las provincias)")
    print(df["radiance_mean"].describe().round(3).to_string())
    return df


def correlacion_con_demanda(nac: pd.DataFrame, prov_t: pd.DataFrame, viirs: pd.DataFrame) -> None:
    _seccion("CORRELACIÓN CON DEMANDA REAL (log)")
    dem = _cargar_demanda_real()
    dem_nac = dem.groupby("periodo", as_index=False)["ventas_real"].sum()
    dem_nac["log_real"] = np.log1p(dem_nac["ventas_real"])

    if not nac.empty:
        _sub("Trends nacional vs demanda nacional (log) — Pearson y con lag=1,3,6")
        m = nac.reset_index().merge(dem_nac, on="periodo", how="inner")
        for col in nac.columns:
            base = m[col].corr(m["log_real"])
            lags = []
            for L in (1, 3, 6):
                s = m[col].shift(L)
                lags.append(s.corr(m["log_real"]))
            print(f"  {col:42s}  ρ0={base:+.3f}   ρ_lag1={lags[0]:+.3f}   "
                  f"ρ_lag3={lags[1]:+.3f}   ρ_lag6={lags[2]:+.3f}")

    if not prov_t.empty:
        _sub("Trends provincial vs demanda provincial (log) — promedio ρ por keyword")
        dem["log_real"] = np.log1p(dem["ventas_real"])
        merged = prov_t.merge(dem[["provincia", "periodo", "log_real"]],
                              on=["provincia", "periodo"], how="inner")
        kws = [c for c in prov_t.columns if c not in ("provincia_iso", "provincia", "periodo")]
        for k in kws:
            corrs = merged.groupby("provincia").apply(
                lambda g: g[k].corr(g["log_real"]), include_groups=False
            )
            print(f"  {k:15s}  ρ_promedio={corrs.mean():+.3f}   "
                  f"ρ_mediana={corrs.median():+.3f}   "
                  f"provs con ρ>0.3: {(corrs > 0.3).sum()}/{corrs.size}")

    if not viirs.empty:
        _sub("VIIRS provincial vs demanda provincial (log) — ρ por provincia")
        dem["log_real"] = np.log1p(dem["ventas_real"])
        merged = viirs.merge(dem[["provincia", "periodo", "log_real"]],
                             on=["provincia", "periodo"], how="inner")
        merged["log_rad"] = np.log1p(merged["radiance_mean"].clip(lower=0))
        corrs = merged.groupby("provincia").apply(
            lambda g: g["log_rad"].corr(g["log_real"]), include_groups=False
        ).sort_values(ascending=False)
        print(corrs.round(3).to_string())
        print(f"\n  ρ_promedio = {corrs.mean():+.3f}   "
              f"ρ_mediana = {corrs.median():+.3f}   "
              f"provs con ρ>0.3: {(corrs > 0.3).sum()}/{corrs.size}")


def main() -> None:
    nac = diagnostico_trends_nacional()
    prov = diagnostico_trends_provincial()
    viirs = diagnostico_viirs()
    correlacion_con_demanda(nac, prov, viirs)


if __name__ == "__main__":
    main()
