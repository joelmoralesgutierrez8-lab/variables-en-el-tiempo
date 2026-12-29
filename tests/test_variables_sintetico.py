"""Pruebas unitarias sintéticas de `construir_variables` (corren en CI sin Parquet local)."""

import numpy as np
import pandas as pd
import pytest

from pit.variables import construir_variables


def _dia(n: int) -> pd.Timestamp:
    return pd.Timestamp("2018-04-01") + pd.Timedelta(days=n)


@pytest.fixture
def eventos_sinteticos() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CUSTOMER_ID": [10, 10, 10, 10, 10, 10, 20, 20],
            "TERMINAL_ID": [1, 1, 1, 1, 1, 1, 1, 2],
            "TX_DATETIME": [_dia(n) for n in (3, 8, 11, 15, 20, 25, 10, 12)],
            "TX_AMOUNT": [50.0, 60.0, 70.0, 80.0, 250.0, 40.0, 100.0, 90.0],
            "TX_FRAUD": [1, 0, 1, 1, 1, 0, 0, 1],
        }
    )


def test_construir_variables_forma_y_columnas(eventos_sinteticos):
    X = construir_variables(eventos_sinteticos, eventos_sinteticos)
    assert X.shape == (len(eventos_sinteticos), 15)
    assert list(X.columns) == [
        "monto",
        "hora",
        "fin_semana",
        "cliente_n_1d",
        "cliente_monto_medio_1d",
        "cliente_n_7d",
        "cliente_monto_medio_7d",
        "cliente_n_30d",
        "cliente_monto_medio_30d",
        "terminal_n_1d",
        "terminal_riesgo_1d",
        "terminal_n_7d",
        "terminal_riesgo_7d",
        "terminal_n_30d",
        "terminal_riesgo_30d",
    ]


def test_construir_variables_sintetico_sin_fuga_y_lote_igual_uno_a_uno(eventos_sinteticos):
    consulta = eventos_sinteticos.iloc[[4]]  # día 20, cliente 10, terminal 1
    antes = construir_variables(consulta, eventos_sinteticos)

    # Alterar futuro (>= día 20) y etiquetas no confirmadas (>= día 13)
    cambiado = eventos_sinteticos.copy()
    cambiado.loc[cambiado["TX_DATETIME"] >= _dia(20), "TX_AMOUNT"] = 9999.0
    cambiado.loc[cambiado["TX_DATETIME"] >= _dia(13), "TX_FRAUD"] = (
        1 - cambiado.loc[cambiado["TX_DATETIME"] >= _dia(13), "TX_FRAUD"]
    )
    despues = construir_variables(consulta, cambiado)
    pd.testing.assert_frame_equal(antes, despues)

    # Verificación exacta: en [6, 13) terminal 1 tuvo días 8 (0), 10 (0) y 11 (1) -> n=3, riesgo=1/3
    assert int(antes["terminal_n_7d"].iloc[0]) == 3
    assert np.isclose(antes["terminal_riesgo_7d"].iloc[0], 1 / 3)

    # Lote vs. una por una con la tabla conocida en el instante exacto
    lote = construir_variables(eventos_sinteticos, eventos_sinteticos)
    filas = []
    for idx in eventos_sinteticos.index:
        fila = eventos_sinteticos.loc[[idx]]
        momento = fila["TX_DATETIME"].iloc[0]
        conocido = eventos_sinteticos[eventos_sinteticos["TX_DATETIME"] < momento].copy()
        sin_confirmar = conocido["TX_DATETIME"] >= momento - pd.Timedelta(days=7)
        conocido.loc[sin_confirmar, "TX_FRAUD"] = 1 - conocido.loc[sin_confirmar, "TX_FRAUD"]
        filas.append(construir_variables(fila, conocido))
    una_por_una = pd.concat(filas)
    pd.testing.assert_frame_equal(lote, una_por_una)
