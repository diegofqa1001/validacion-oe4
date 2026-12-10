"""Robustez del motor adaptativo (Cap. 6-7) frente al protocolo del Cap. 5.

Puente factorial entre los dos protocolos empiricos del OE4:
  R0  Cap. 7 tal como se publico (snapshot_oe4, 126/63, cargo fijo, estab. vol.)
  R1  datos del Cap. 5 (snapshot_2026-08-31, 2015-2024, 25/18) con protocolo Cap. 7
  R2  R1 + ventana 252 / paso 21 (cargo fijo)
  R3  R2 + liquidez por monto negociado (precio x volumen), metricas 70-20-10
  R4  protocolo completo del Cap. 5: backtest de repo_OWA (252/21, 10 pb x rotacion
      con deriva), liquidez por monto, pruebas A (Spearman por ventana, Newey-West)
      y B (permutacion exacta 8!) de la seccion 5.3.
  R4b como R4 sin volumenes (aisla el efecto del 4.o criterio bajo el protocolo Cap. 5).
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, "..", ".."))  # carpeta que contiene validacion-oe4, motor-owa-v2 y repo_OWA
sys.path.insert(0, f"{BASE}/motor-owa-v2/src")
sys.path.insert(0, f"{BASE}/repo_OWA")
from motor_owa.config import EngineConfig
from motor_owa.engine import RecommendationEngine
from motor_owa.portfolio import PortfolioBuilder
from motor_owa.profiles import all_profiles
from motor_owa.data import load_csv
from src.data import cargar
from src.backtest import backtest
from src.inference import monotonia_por_ventana, permutacion_exacta

OUT = os.path.join(HERE, "..", "results", "robustez")
os.makedirs(OUT, exist_ok=True)


def panel(px, vol, lookback, horizon, label, mkt):
    cfg = EngineConfig(lookback=lookback, horizon=horizon)
    eng = RecommendationEngine(px, cfg, volumes=vol)
    m = eng.panel_backtest()
    pp = pd.DataFrame(m["per_profile"]).T
    pp.to_csv(f"{OUT}/{label}_{mkt}_metricas.csv")
    m["records"].to_csv(f"{OUT}/{label}_{mkt}_registros.csv", index=False)
    rec = m["records"]
    # coherencia por ventana (prueba A sobre la rejilla del panel)
    piv = rec.pivot(index="t", columns="profile", values="vol")[
        [p.name for p in eng.profiles]]
    alphas = [p.alpha for p in eng.profiles]
    A = monotonia_por_ventana(alphas, piv.values)
    return {"escenario": label, "mercado": mkt, "dias": len(px),
            "activos": px.shape[1], "ventanas": int(rec["t"].nunique()),
            "coh_vol": m["coherence_vol"], "coh_ret": m["coherence_ret"],
            "rhoA_medio": A["rho_medio"], "pct_vent_pos": A["pct_ventanas_pos"],
            "vol_guardian": m["mean_vol"]["Guardian"],
            "vol_visionary": m["mean_vol"]["Visionary"],
            "rmse_min": pp["rmse"].min(), "rmse_max": pp["rmse"].max(),
            "ndcg_min": pp["ndcg_at_k"].min(), "ndcg_max": pp["ndcg_at_k"].max(),
            "consord_min": pp["ordinal_consistency"].min(),
            "consord_max": pp["ordinal_consistency"].max(),
            "mean_vol": m["mean_vol"], "mean_ret": m["mean_ret"]}


def cap5(px, vol, label, mkt):
    cfg = EngineConfig(lookback=252, horizon=21)
    builder = PortfolioBuilder(px, cfg, vol)
    profs = all_profiles(cfg.anchors)
    cols = list(px.columns)
    vols_w, rows, series = [], [], {}
    for p in profs:
        def fn(t, R_in, p=p):
            # pesos con informacion hasta t inclusive (igual que repo_OWA)
            w = builder.build(p, t + 1).weights
            return w.reindex(cols).fillna(0.0).values
        bt = backtest(px, fn)
        series[p.name] = bt["serie"]
        vols_w.append([v["vol"] for v in bt["por_ventana"]])
        s = bt["serie"]
        rows.append({"perfil": p.name, "orness": p.alpha,
                     "vol_media_%": 100 * np.mean([v["vol"] for v in bt["por_ventana"]]),
                     "vol_serie_%": 100 * s.std(ddof=1) * np.sqrt(252),
                     "ret_%": 100 * s.mean() * 252,
                     "rotacion_media": np.mean([v["rotacion"] for v in bt["por_ventana"]][1:])})
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/{label}_{mkt}_perfiles.csv", index=False)
    alphas = [p.alpha for p in profs]
    A = monotonia_por_ventana(alphas, np.array(vols_w).T)
    B = permutacion_exacta(alphas, tab["vol_media_%"].values)
    Bret = permutacion_exacta(alphas, tab["ret_%"].values)
    return {"escenario": label, "mercado": mkt, "dias": len(px),
            "activos": px.shape[1], "ventanas": A["n_ventanas"],
            "rhoA_medio": A["rho_medio"], "tA_NW": A["t_NW"], "pA_NW": A["p_NW"],
            "pct_vent_pos": A["pct_ventanas_pos"],
            "rhoB_perm": B["rho_obs"], "pB_perm": B["p_perm"],
            "rhoB_ret": Bret["rho_obs"],
            "vol_guardian": tab["vol_media_%"].iloc[0] / 100,
            "vol_visionary": tab["vol_media_%"].iloc[-1] / 100,
            "rot_min": tab["rotacion_media"].min(), "rot_max": tab["rotacion_media"].max(),
            "tabla": tab.to_dict("records")}


def main():
    out = []
    oe4 = f"{BASE}/validacion-oe4/data/snapshot_oe4"
    for mkt in ("us", "co"):
        px0 = load_csv(f"{oe4}/{mkt}_precios.csv")
        out.append(panel(px0, None, 126, 63, "R0", mkt))
        px, v = cargar(mkt.upper())
        monto = (px * v.reindex(px.index).fillna(0.0))
        out.append(panel(px, None, 126, 63, "R1", mkt))
        out.append(panel(px, None, 252, 21, "R2", mkt))
        out.append(panel(px, monto, 252, 21, "R3", mkt))
        out.append(cap5(px, monto, "R4", mkt))
        out.append(cap5(px, None, "R4b", mkt))
        print(mkt, "listo", flush=True)
    with open(f"{OUT}/resumen.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    cols = ["escenario", "mercado", "dias", "activos", "ventanas", "coh_vol",
            "coh_ret", "rhoA_medio", "tA_NW", "pct_vent_pos", "rhoB_perm",
            "pB_perm", "rhoB_ret", "vol_guardian", "vol_visionary", "ndcg_min",
            "ndcg_max", "rmse_min", "rmse_max", "consord_min", "consord_max",
            "rot_min", "rot_max"]
    df = pd.DataFrame(out).reindex(columns=cols)
    df.to_csv(f"{OUT}/resumen.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
