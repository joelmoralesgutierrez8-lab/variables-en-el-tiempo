"""Construcción de la matriz completa de variables sin fuga temporal (point-in-time).

Una sola función (`construir_variables`) para entrenamiento en lote y servicio en producción.
"""

from __future__ import annotations

import pandas as pd

from pit.ventanas import ventana_rapida

VENTANAS = (1, 7, 30)

# (prefijo, columna_entidad, columna_valor, nombre_media, demora_dias)
FUENTES = (
    ("cliente", "CUSTOMER_ID", "TX_AMOUNT", "monto_medio", 0),
    ("terminal", "TERMINAL_ID", "TX_FRAUD", "riesgo", 7),
)


def construir_variables(
    consultas: pd.DataFrame,
    eventos: pd.DataFrame,
    fuentes: tuple[tuple[str, str, str, str, int], ...] = FUENTES,
    ventanas: tuple[int, ...] = VENTANAS,
) -> pd.DataFrame:
    """Construye las 15 variables point-in-time (3 base + 12 históricas por ventana)."""
    X = pd.DataFrame(
        {
            "monto": consultas["TX_AMOUNT"],
            "hora": consultas["TX_DATETIME"].dt.hour.astype("int8"),
            "fin_semana": (consultas["TX_DATETIME"].dt.day_of_week >= 5).astype("int8"),
        },
        index=consultas.index,
    )

    # TODO 1: ciclo que agrega dos columnas (conteo y media) por cada fuente y ventana
    for prefijo, entidad, valor, nombre_media, demora in fuentes:
        for ventana in ventanas:
            res = ventana_rapida(
                consultas,
                eventos,
                entidad,
                valor,
                ventana_dias=ventana,
                demora_dias=demora,
            )
            X[f"{prefijo}_n_{ventana}d"] = res["n"]
            X[f"{prefijo}_{nombre_media}_{ventana}d"] = res["media"]

    return X
