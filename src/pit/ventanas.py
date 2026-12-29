"""Cálculo de variables históricas por ventana con demora (point-in-time)."""

import numpy as np
import pandas as pd


def ventana_lenta(
    eventos,
    entidad,
    valor,
    id_entidad,
    momento,
    ventana_dias,
    demora_dias=0,
):
    """Devuelve (n, media) de `valor` para una entidad en el intervalo
    [momento - demora - ventana, momento - demora)."""
    fin = momento - pd.Timedelta(days=demora_dias)
    inicio = fin - pd.Timedelta(days=ventana_dias)

    mascara = (
        (eventos[entidad] == id_entidad)
        & (eventos["TX_DATETIME"] >= inicio)
        & (eventos["TX_DATETIME"] < fin)
    )
    subconjunto = eventos.loc[mascara, valor]
    n = int(len(subconjunto))
    if n == 0:
        return 0, float("nan")
    return n, float(subconjunto.mean())


def _acumulados(eventos, entidad, valor):
    ev = eventos[[entidad, "TX_DATETIME", valor]].sort_values("TX_DATETIME")
    ev["n"] = ev.groupby(entidad).cumcount() + 1
    ev["s"] = ev[valor].astype("float64").groupby(ev[entidad]).cumsum()
    return ev[[entidad, "TX_DATETIME", "n", "s"]]


def _antes_de(consultas, acum, entidad, resta_dias):
    """n y s acumulados estrictamente antes de (fecha - resta_dias)."""
    izq = consultas[[entidad, "TX_DATETIME"]].copy()
    izq["TX_DATETIME"] = izq["TX_DATETIME"] - pd.Timedelta(days=resta_dias)
    izq["orden"] = np.arange(len(izq))
    izq = izq.sort_values("TX_DATETIME")
    r = pd.merge_asof(
        izq,
        acum,
        on="TX_DATETIME",
        by=entidad,
        allow_exact_matches=False,
    )
    return r.sort_values("orden")[["n", "s"]].fillna(0).to_numpy()


def ventana_rapida(consultas, eventos, entidad, valor,
                   ventana_dias, demora_dias=0):
    acum = _acumulados(eventos, entidad, valor)
    fin = _antes_de(consultas, acum, entidad, demora_dias)
    inicio = _antes_de(consultas, acum, entidad, demora_dias + ventana_dias)
    n, s = (fin - inicio).T
    media = np.divide(s, n, out=np.full(len(n), np.nan), where=n > 0)
    return pd.DataFrame({"n": n.astype(int), "media": media},
                        index=consultas.index)
