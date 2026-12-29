"""Fase 3 — Caer en la trampa: evaluación de fuga temporal por tabla completa (Modelo A).

Partición estrictamente temporal:
- Entrenamiento: 2018-06-01 a 2018-08-01 (exclusivo)
- Hueco (demora de etiqueta): 2018-08-01 a 2018-08-07
- Prueba: 2018-08-08 a 2018-09-01 (exclusivo)
- Confirmación (septiembre): reservada hasta el final de la Fase 7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

SEMILLAS = (0, 1, 2)
HIPERPARAMETROS = {
    "max_iter": 200,
    "learning_rate": 0.05,
}

# 1. Cargar datos y definir máscaras temporales
df = pd.read_parquet("data/transacciones.parquet")
entrena = (df["TX_DATETIME"] >= "2018-06-01") & (df["TX_DATETIME"] < "2018-08-01")
prueba = (df["TX_DATETIME"] >= "2018-08-08") & (df["TX_DATETIME"] < "2018-09-01")
y = df["TX_FRAUD"]

# Controles de partición
assert int(entrena.sum()) == 584_546, f"Entrenamiento esperado 584,546, obtenido {entrena.sum()}"
assert int(prueba.sum()) == 229_584, f"Prueba esperada 229,584, obtenida {prueba.sum()}"
assert int(y[prueba].sum()) == 2_043, f"Fraudes en prueba esperados 2,043, obtenidos {y[prueba].sum()}"

# 2. Variables base (solo la transacción, sin historia)
base = pd.DataFrame(
    {
        "monto": df["TX_AMOUNT"],
        "hora": df["TX_DATETIME"].dt.hour.astype("int8"),
        "fin_semana": (df["TX_DATETIME"].dt.day_of_week >= 5).astype("int8"),
    },
    index=df.index,
)

# 3. Variables con fuga (agregadas sobre los 183 días completos)
con_fuga = base.copy()
con_fuga["cliente_n"] = df.groupby("CUSTOMER_ID")["TX_AMOUNT"].transform("size")
con_fuga["cliente_monto_medio"] = df.groupby("CUSTOMER_ID")["TX_AMOUNT"].transform("mean")
con_fuga["terminal_n"] = df.groupby("TERMINAL_ID")["TX_AMOUNT"].transform("size")
con_fuga["terminal_riesgo"] = df.groupby("TERMINAL_ID")["TX_FRAUD"].transform("mean")


def evaluar(X: pd.DataFrame, nombre: str) -> tuple[float, float]:
    """Entrena HistGradientBoostingClassifier con 3 semillas e imprime ROC-AUC y AP en prueba."""
    aucs: list[float] = []
    aps: list[float] = []

    X_train, y_train = X.loc[entrena], y.loc[entrena]
    X_test, y_test = X.loc[prueba], y.loc[prueba]

    for semilla in SEMILLAS:
        modelo = HistGradientBoostingClassifier(**HIPERPARAMETROS, random_state=semilla)
        modelo.fit(X_train, y_train)
        prob = modelo.predict_proba(X_test)[:, 1]
        aucs.append(float(roc_auc_score(y_test, prob)))
        aps.append(float(average_precision_score(y_test, prob)))

    auc_medio = float(np.mean(aucs))
    ap_medio = float(np.mean(aps))
    print(f"{nombre:<50} | AUC = {auc_medio:.4f} | AP = {ap_medio:.4f}")
    return auc_medio, ap_medio


if __name__ == "__main__":
    auc_0, _ = evaluar(base, "0, solo la transacción")
    auc_a, _ = evaluar(con_fuga, "A, tabla completa (con terminal_riesgo)")
    auc_a_sin_riesgo, _ = evaluar(
        con_fuga.drop(columns=["terminal_riesgo"]),
        "A sin terminal_riesgo (solo montos y conteos)",
    )

    # Controles de desempeño
    assert abs(auc_0 - 0.635) < 0.02, f"Modelo 0 fuera de rango esperado (~0.63): {auc_0:.4f}"
    assert auc_a > 0.95, f"Modelo A con fuga debería superar 0.95 de AUC: {auc_a:.4f}"
