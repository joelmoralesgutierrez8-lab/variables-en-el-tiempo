import math

import pandas as pd
import pytest

from pit.ventanas import ventana_lenta


def dia(n):
    return pd.Timestamp("2018-04-01") + pd.Timedelta(days=n)


@pytest.fixture
def eventos():
    return pd.DataFrame({
        "TERMINAL_ID": [1, 1, 1, 1, 1, 1, 2],
        "TX_DATETIME": [dia(n) for n in (3, 8, 11, 15, 20, 25, 10)],
        "TX_FRAUD": [1, 0, 1, 1, 1, 0, 1],
    })


def riesgo(eventos, momento, demora, terminal=1):
    return ventana_lenta(eventos, "TERMINAL_ID", "TX_FRAUD", terminal,
                         momento, ventana_dias=7, demora_dias=demora)


def test_ejercicio_a_mano(eventos):
    n, media = riesgo(eventos, dia(20), demora=7)
    assert n == 2
    assert media == pytest.approx(0.5)


def test_incluye_el_inicio_y_excluye_el_final(eventos):
    # intervalo [8, 15): entran los días 8 y 11, no el 15
    n, _ = riesgo(eventos, dia(22), demora=7)
    assert n == 2


def test_no_cuenta_la_propia_transaccion(eventos):
    # intervalo [13, 20): entra el día 15, no el 20
    n, _ = riesgo(eventos, dia(20), demora=0)
    assert n == 1


def test_sin_historia_da_nan(eventos):
    n, media = riesgo(eventos, dia(3), demora=0)
    assert n == 0
    assert math.isnan(media)


def test_alterar_el_futuro_no_cambia_nada(eventos):
    antes = riesgo(eventos, dia(20), demora=7)
    cambiado = eventos.copy()
    cambiado.loc[cambiado["TX_DATETIME"] >= dia(13), "TX_FRAUD"] = 0
    assert riesgo(cambiado, dia(20), demora=7) == antes
