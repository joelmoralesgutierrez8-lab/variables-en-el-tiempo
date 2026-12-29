"""Cálculo de variables históricas por ventana con demora (point-in-time)."""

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
