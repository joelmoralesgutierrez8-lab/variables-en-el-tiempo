import numpy as np
import pandas as pd
import pytest

from pit.ventanas import ventana_lenta, ventana_rapida


@pytest.fixture(scope="module")
def tabla():
    return pd.read_parquet("data/transacciones.parquet")


@pytest.mark.datos
@pytest.mark.parametrize("entidad, valor, ventana, demora", [
    ("TERMINAL_ID", "TX_FRAUD", 7, 7),
    ("TERMINAL_ID", "TX_FRAUD", 1, 0),
    ("CUSTOMER_ID", "TX_AMOUNT", 30, 0),
])
def test_rapida_igual_a_lenta(tabla, entidad, valor, ventana, demora):
    consultas = tabla.sample(400, random_state=0)
    rapida = ventana_rapida(consultas, tabla, entidad, valor, ventana, demora)
    lenta = [
        ventana_lenta(tabla, entidad, valor, e, t, ventana, demora)
        for e, t in zip(consultas[entidad], consultas["TX_DATETIME"])
    ]
    n, media = zip(*lenta)
    np.testing.assert_array_equal(rapida["n"], n)
    np.testing.assert_allclose(rapida["media"], media, atol=1e-9)


def test_empate_en_el_mismo_segundo():
    t = pd.Timestamp("2018-04-10")
    ev = pd.DataFrame({
        "TERMINAL_ID": [1, 1, 1],
        "TX_DATETIME": [t - pd.Timedelta(days=1), t, t],
        "TX_FRAUD": [0, 1, 1],
    })
    r = ventana_rapida(ev, ev, "TERMINAL_ID", "TX_FRAUD", 7)
    assert r["n"].tolist() == [0, 1, 1]
    assert r["media"].iloc[1] == 0
