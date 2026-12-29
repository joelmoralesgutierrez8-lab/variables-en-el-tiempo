import pandas as pd
import pytest

from pit.variables import construir_variables


pytestmark = pytest.mark.datos


@pytest.fixture(scope="module")
def tabla():
    return pd.read_parquet("data/transacciones.parquet")


def test_alterar_el_futuro_no_cambia_variables(tabla):
    """Alterar eventos futuros y etiquetas aún dentro de la demora de 7 días
    no debe cambiar ninguna de las 15 variables calculadas antes del corte."""
    corte = pd.Timestamp("2018-08-15")
    consultas = tabla[
        (tabla["TX_DATETIME"] >= "2018-08-08") & (tabla["TX_DATETIME"] < corte)
    ].sample(200, random_state=0)

    antes = construir_variables(consultas, tabla)

    cambiada = tabla.copy()
    futuro = cambiada["TX_DATETIME"] >= corte
    sin_confirmar = cambiada["TX_DATETIME"] >= corte - pd.Timedelta(days=7)
    cambiada.loc[futuro, "TX_AMOUNT"] = cambiada.loc[futuro, "TX_AMOUNT"] * 10
    cambiada.loc[sin_confirmar, "TX_FRAUD"] = 1 - cambiada.loc[sin_confirmar, "TX_FRAUD"]

    despues = construir_variables(consultas, cambiada)
    pd.testing.assert_frame_equal(antes, despues)


def test_en_lote_igual_a_una_por_una(tabla):
    """Calcular variables en lote sobre toda la tabla debe coincidir exactamente
    con calcularlas una por una usando solo lo que se conocía en ese momento."""
    consultas = tabla[
        (tabla["TX_DATETIME"] >= "2018-08-08") & (tabla["TX_DATETIME"] < "2018-09-01")
    ].sample(15, random_state=0)

    lote = construir_variables(consultas, tabla)

    filas = []
    for idx in consultas.index:
        fila = consultas.loc[[idx]]
        momento = fila["TX_DATETIME"].iloc[0]
        cliente = fila["CUSTOMER_ID"].iloc[0]
        terminal = fila["TERMINAL_ID"].iloc[0]

        # TODO 2: la tabla tal como se conocía en ese momento:
        # solo eventos estrictamente anteriores a `momento` y sin etiquetas
        # confirmadas de los últimos 7 días (demora de etiqueta).
        conocido = tabla.loc[
            (tabla["TX_DATETIME"] < momento)
            & ((tabla["CUSTOMER_ID"] == cliente) | (tabla["TERMINAL_ID"] == terminal))
        ].copy()
        sin_confirmar = conocido["TX_DATETIME"] >= momento - pd.Timedelta(days=7)
        conocido.loc[sin_confirmar, "TX_FRAUD"] = 1 - conocido.loc[sin_confirmar, "TX_FRAUD"]

        filas.append(construir_variables(fila, conocido))

    una_por_una = pd.concat(filas)
    pd.testing.assert_frame_equal(lote, una_por_una)


def test_variable_con_fuga_de_A_si_cambia_con_el_futuro(tabla):
    """Confirma que la prueba de alterar el futuro sí falla con la variable de A."""
    corte = pd.Timestamp("2018-08-15")
    consultas_idx = tabla[
        (tabla["TX_DATETIME"] >= "2018-08-08") & (tabla["TX_DATETIME"] < corte)
    ].sample(200, random_state=0).index

    antes = tabla.groupby("TERMINAL_ID")["TX_FRAUD"].transform("mean").loc[consultas_idx]

    cambiada = tabla.copy()
    cambiada.loc[cambiada["TX_DATETIME"] >= corte, "TX_FRAUD"] = (
        1 - cambiada.loc[cambiada["TX_DATETIME"] >= corte, "TX_FRAUD"]
    )
    despues = cambiada.groupby("TERMINAL_ID")["TX_FRAUD"].transform("mean").loc[consultas_idx]

    assert not antes.equals(despues)
