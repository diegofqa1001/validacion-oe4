"""Coeficiente de determinacion (R2) entre particiones (complemento de la Tabla 7.2).

El anteproyecto lista el R2 entre los indicadores de error esperados. Este guion
lo calcula sobre los mismos pares que el RMSE, el MAE y el MAPE de la Tabla 7.2:
el puntaje OWA medio de cada activo en la particion de verificacion (s_ve) como
prediccion del puntaje medio en la de validacion (s_va), por perfil y mercado.
R2 = 1 - SS_res / SS_tot, con SS_res = sum (s_va - s_ve)^2 y
SS_tot = sum (s_va - media(s_va))^2. Se reporta tambien el cuadrado de la
correlacion de Pearson entre ambos vectores. Comprueba que el RMSE coincide con
results/{us,co}_metricas_motor.csv.

Uso: python scripts/r2_particiones.py
Salida: results/r2_particiones.csv
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "motor-owa-v2", "src"))

import numpy as np
import pandas as pd

from motor_owa.config import EngineConfig
from motor_owa.data import load_csv
from motor_owa.engine import RecommendationEngine
from motor_owa.validation import rmse, split_70_20_10

SNAP = os.path.join(HERE, "..", "data", "snapshot_oe4")
RES = os.path.join(HERE, "..", "results")

rows = []
for mkt in ("us", "co"):
    px = load_csv(os.path.join(SNAP, f"{mkt}_precios.csv"))
    cfg = EngineConfig()
    eng = RecommendationEngine(px, cfg)
    t_grid = list(range(cfg.lookback, len(px) - cfg.horizon, cfg.horizon))
    _, ve, va = split_70_20_10(len(t_grid))
    ref = pd.read_csv(os.path.join(RES, f"{mkt}_metricas_motor.csv"), index_col=0)
    for p in eng.profiles:
        s_ve = pd.concat([eng.builder.build(p, t).scores.reindex(px.columns) for t in t_grid[ve]], axis=1).mean(axis=1)
        s_va = pd.concat([eng.builder.build(p, t).scores.reindex(px.columns) for t in t_grid[va]], axis=1).mean(axis=1)
        common = s_ve.dropna().index.intersection(s_va.dropna().index)
        sv, sw = s_ve[common].values, s_va[common].values
        ss_res = float(((sw - sv) ** 2).sum())
        ss_tot = float(((sw - sw.mean()) ** 2).sum())
        r = float(np.corrcoef(sv, sw)[0, 1])
        rows.append({"mercado": mkt, "perfil": p.name, "orness": p.alpha,
                     "n_activos": len(common), "r2": 1 - ss_res / ss_tot,
                     "pearson_r2": r ** 2, "rmse": rmse(sw, sv),
                     "rmse_publicado": ref.loc[p.name, "rmse"]})

out = pd.DataFrame(rows)
assert np.allclose(out["rmse"], out["rmse_publicado"]), "RMSE no coincide con lo publicado"
out.to_csv(os.path.join(RES, "r2_particiones.csv"), index=False)
print(out.round(4).to_string())
