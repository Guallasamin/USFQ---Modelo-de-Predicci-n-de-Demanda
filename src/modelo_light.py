"""Versión LIGHT del predictor de demanda (backtest 2025).

Objetivo: ver "qué pasa" con un modelo simple antes de la versión completa.
- Target: ventas reales (411+413, deflactadas por IPC nacional) por provincia x mes.
- Entreno hasta 2024-12, PRONOSTICO todo 2025 (hold-out) y comparo vs lo real.
- Features con rezago >= 12 meses -> se puede predecir 2025 directo desde 2024
  sin recursión (cada mes de 2025 usa info de 2024, conocida en el corte).
- Comparo LightGBM contra un baseline estacional (naive lag-12).

Uso:
    python -m src.modelo_light
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
CORTE = "2024-12"          # último mes de entrenamiento
TEST_ANIO = 2025           # año a pronosticar y comparar
HORIZON_LAGS = [12, 13, 14, 24]   # solo rezagos >=12 (sin recursión)


def cargar_demanda_real() -> pd.DataFrame:
    """Ventas reales por provincia x mes (deflactadas por IPC nacional)."""
    f = pd.read_parquet(DATA / "f104_ventas_mensual.parquet")
    f["ventas_nom"] = f["VENTAS LOCALES GRAVADAS (411)"] + f["VENTAS LOCALES 0% (413)"]
    g = (f.groupby(["provincia", "periodo"], as_index=False)["ventas_nom"].sum())
    ipc = pd.read_parquet(DATA / "ipc_mensual.parquet")[["periodo", "ipc_indice"]]
    g = g.merge(ipc, on="periodo", how="left")
    g["ventas_real"] = g["ventas_nom"] / (g["ipc_indice"] / 100.0)
    g["anio"] = g["periodo"].str[:4].astype(int)
    g["mes"] = g["periodo"].str[5:7].astype(int)
    return g


def credito_real_nacional() -> pd.DataFrame:
    """Cartera (14) del TOTAL BANCOS PRIVADOS, deflactada, por mes (nacional)."""
    b = pd.read_parquet(DATA / "bancos_balance_mensual.parquet")
    c = b[(b.cuenta_codigo == "14") & (b.banco == "TOTAL BANCOS PRIVADOS")]
    c = c[["periodo", "valor_miles_usd"]].rename(columns={"valor_miles_usd": "cartera_nom"})
    ipc = pd.read_parquet(DATA / "ipc_mensual.parquet")[["periodo", "ipc_indice"]]
    c = c.merge(ipc, on="periodo", how="left")
    c["cartera_real"] = c["cartera_nom"] / (c["ipc_indice"] / 100.0)
    return c[["periodo", "cartera_real"]]


def enemdu_wide() -> pd.DataFrame:
    """ENEMDU por provincia x año (indicadores clave en columnas)."""
    e = pd.read_parquet(DATA / "enemdu_laboral_provincia.parquet")
    keep = ["Tasa de empleo adecuado", "Tasa de desempleo", "Sector informal"]
    e = e[e.indicador.isin(keep)]
    w = e.pivot_table(index=["provincia", "anio"], columns="indicador",
                      values="valor_pct").reset_index()
    w.columns = ["provincia", "anio_enemdu", "informal", "desempleo", "empleo_adec"]
    return w


def construir_features(dem: pd.DataFrame, cred: pd.DataFrame, enem: pd.DataFrame) -> pd.DataFrame:
    df = dem.sort_values(["provincia", "periodo"]).copy()
    df["y"] = np.log1p(df["ventas_real"])
    # rezagos del target por provincia
    for L in HORIZON_LAGS:
        df[f"lag{L}"] = df.groupby("provincia")["y"].shift(L)
    # media/desv del año previo (meses t-12..t-23)
    grp = df.groupby("provincia")["y"]
    df["roll_mean_12"] = grp.shift(12).rolling(12).mean().reset_index(level=0, drop=True)
    df["roll_std_12"] = grp.shift(12).rolling(12).std().reset_index(level=0, drop=True)
    # crédito nacional rezagado 12m
    cred = cred.sort_values("periodo").copy()
    cred["cartera_lag12"] = np.log1p(cred["cartera_real"]).shift(12)
    df = df.merge(cred[["periodo", "cartera_lag12"]], on="periodo", how="left")
    # ENEMDU del año anterior (sin fuga: target año Y usa ENEMDU Y-1)
    enem = enem.copy()
    enem["anio_join"] = enem["anio_enemdu"] + 1
    df = df.merge(enem.drop(columns="anio_enemdu"),
                  left_on=["provincia", "anio"], right_on=["provincia", "anio_join"],
                  how="left").drop(columns=["anio_join"])
    for col in ["informal", "desempleo", "empleo_adec"]:
        df[col] = df.groupby("provincia")[col].ffill().bfill()
    # calendario / tendencia
    df["trend"] = (df["anio"] - df["anio"].min()) * 12 + df["mes"]
    df["mes_cat"] = df["mes"].astype("category")
    df["prov_cat"] = df["provincia"].astype("category")
    return df


FEATS = ["lag12", "lag13", "lag14", "lag24", "roll_mean_12", "roll_std_12",
         "cartera_lag12", "informal", "desempleo", "empleo_adec",
         "trend", "mes_cat", "prov_cat"]


def metricas(y_true, y_pred, escala) -> dict:
    err = np.abs(y_true - y_pred)
    return {
        "MAE": err.mean(),
        "MAPE_%": (err / np.abs(y_true)).mean() * 100,
        "MASE": err.mean() / escala,
        "RMSSE": np.sqrt((((y_true - y_pred) ** 2).mean())) / np.sqrt(((escala) ** 2)),
    }


def main() -> None:
    dem = cargar_demanda_real()
    cred = credito_real_nacional()
    enem = enemdu_wide()
    df = construir_features(dem, cred, enem)

    # escala para MASE/RMSSE: error in-sample del naive estacional (lag-12) en train
    train_mask = df["periodo"] <= CORTE
    tr = df[train_mask].dropna(subset=["lag12", "y"])
    escala_mae = np.abs(tr["y"] - tr["lag12"]).mean()

    train = df[train_mask].dropna(subset=FEATS + ["y"])
    test = df[(df["anio"] == TEST_ANIO)].dropna(subset=FEATS + ["y"]).copy()

    log.info("Train: %d filas (%s..%s) | Test 2025: %d filas | provincias=%d",
             len(train), train.periodo.min(), train.periodo.max(),
             len(test), test.provincia.nunique())

    model = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
    model.fit(train[FEATS], train["y"], categorical_feature=["mes_cat", "prov_cat"])

    test["yhat_log"] = model.predict(test[FEATS])
    # de vuelta a USD reales
    test["pred_lgbm"] = np.expm1(test["yhat_log"])
    test["pred_naive"] = np.expm1(test["lag12"])
    test["real"] = test["ventas_real"]

    # --- métricas a nivel provincia x mes (espacio real, USD) ---
    esc_usd = np.expm1(escala_mae)  # aprox de escala en USD (referencial)
    print("\n" + "=" * 70)
    print(f"BACKTEST 2025  (entrenado hasta {CORTE})")
    print("=" * 70)
    for nombre, col in [("LightGBM", "pred_lgbm"), ("Naive estacional", "pred_naive")]:
        err = np.abs(test["real"] - test[col])
        mape = (err / test["real"].abs()).mean() * 100
        mae = err.mean()
        print(f"\n{nombre:18s} | MAE={mae:,.0f} USD real | MAPE={mape:5.1f}%")

    # MASE/RMSSE en log-space (comparable, escala-libre)
    print("\n--- métricas escala-libre (log-space) ---")
    for nombre, col in [("LightGBM", "yhat_log"), ("Naive estacional", "lag12")]:
        m = metricas(test["y"].values, test[col].values, escala_mae)
        print(f"{nombre:18s} | MASE={m['MASE']:.3f} | RMSSE={m['RMSSE']:.3f}  "
              f"(MASE<1 = mejor que naive)")

    # --- agregado NACIONAL: 2025 real vs pronóstico, mes a mes ---
    nac = (test.groupby("mes")[["real", "pred_lgbm", "pred_naive"]].sum())
    nac["err_lgbm_%"] = (nac["pred_lgbm"] / nac["real"] - 1) * 100
    print("\n--- AGREGADO NACIONAL 2025 (millones USD reales) ---")
    show = nac.copy()
    for c in ["real", "pred_lgbm", "pred_naive"]:
        show[c] = show[c] / 1e6
    print(show.round(1).to_string())
    tot_real = nac["real"].sum(); tot_pred = nac["pred_lgbm"].sum()
    print(f"\nTOTAL 2025  real={tot_real/1e6:,.0f} M | pred LGBM={tot_pred/1e6:,.0f} M | "
          f"desvío={ (tot_pred/tot_real-1)*100:+.1f}%")

    # importancia de features
    imp = pd.Series(model.feature_importances_, index=FEATS).sort_values(ascending=False)
    print("\n--- importancia de features (LightGBM) ---")
    print(imp.to_string())

    # guardar predicciones para revisión
    out = test[["provincia", "periodo", "real", "pred_lgbm", "pred_naive"]].copy()
    out.to_csv(DATA / "backtest_2025_light.csv", index=False)
    print(f"\n-> {DATA / 'backtest_2025_light.csv'}")


if __name__ == "__main__":
    main()
