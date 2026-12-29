"""Fase 7 — Experimento completo: comparación de las 5 configuraciones en agosto y septiembre.

Configuraciones evaluadas con exactamente el mismo modelo (HistGradientBoostingClassifier,
max_iter=200, learning_rate=0.05, promedio de 3 semillas):

- 0:                solo variables de la transacción (línea base sin historia).
- A:                promedios/conteos de toda la tabla (el AUC inflado que presumirías).
- A en producción:  el mismo modelo entrenado en A, evaluado con esas columnas usando
                    únicamente el pasado conocido (demora 0 en cliente, demora 7d en terminal).
- B:                ventanas point-in-time (1, 7 y 30d) SIN demora de etiqueta (fuga sutil).
- C:                ventanas point-in-time (1, 7 y 30d) CON demora de 7 días (modelo honesto).

Partición estrictamente temporal:
- Historia / calentamiento: 2018-04-01 a 2018-05-31
- Entrenamiento:            2018-06-01 a 2018-07-31
- Hueco (demora 7 días):    2018-08-01 a 2018-08-07
- Prueba (agosto):          2018-08-08 a 2018-08-31
- Confirmación (septiembre):2018-09-08 a 2018-09-30 (mirada una sola vez, al final)
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from pit.variables import FUENTES, VENTANAS, construir_variables
from pit.ventanas import ventana_rapida

SEMILLAS = (0, 1, 2)
HIPERPARAMETROS = {
    "max_iter": 200,
    "learning_rate": 0.05,
}

FUENTES_SIN_DEMORA = (
    ("cliente", "CUSTOMER_ID", "TX_AMOUNT", "monto_medio", 0),
    ("terminal", "TERMINAL_ID", "TX_FRAUD", "riesgo", 0),
)


def construir_base(df: pd.DataFrame) -> pd.DataFrame:
    """Variables disponibles al instante de la transacción (Clave 0)."""
    return pd.DataFrame(
        {
            "monto": df["TX_AMOUNT"],
            "hora": df["TX_DATETIME"].dt.hour.astype("int8"),
            "fin_semana": (df["TX_DATETIME"].dt.day_of_week >= 5).astype("int8"),
        },
        index=df.index,
    )


def construir_A_tabla_completa(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Variables con fuga de tabla completa (Clave A)."""
    X = base.copy()
    X["cliente_n"] = df.groupby("CUSTOMER_ID")["TX_AMOUNT"].transform("size")
    X["cliente_monto_medio"] = df.groupby("CUSTOMER_ID")["TX_AMOUNT"].transform("mean")
    X["terminal_n"] = df.groupby("TERMINAL_ID")["TX_AMOUNT"].transform("size")
    X["terminal_riesgo"] = df.groupby("TERMINAL_ID")["TX_FRAUD"].transform("mean")
    return X


def construir_A_pasado_conocido(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Mismas columnas de A calculadas solo con el pasado conocido (para evaluar A en producción).

    Se usa una ventana de 365 días (> 183 días del dataset) para obtener el acumulado
    histórico expandido estrictamente anterior a `t` (cliente, demora 0) y a `t - 7d`
    (terminal, demora 7 días).
    """
    cli = ventana_rapida(df, df, "CUSTOMER_ID", "TX_AMOUNT", ventana_dias=365, demora_dias=0)
    term = ventana_rapida(df, df, "TERMINAL_ID", "TX_FRAUD", ventana_dias=365, demora_dias=7)
    X = base.copy()
    X["cliente_n"] = cli["n"]
    X["cliente_monto_medio"] = cli["media"]
    X["terminal_n"] = term["n"]
    X["terminal_riesgo"] = term["media"]
    return X


def evaluar_configuracion(
    X_train_full: pd.DataFrame,
    X_eval_full: pd.DataFrame,
    y: pd.Series,
    m_entrena: pd.Series,
    m_agosto: pd.Series,
    m_septiembre: pd.Series,
) -> dict[str, float]:
    """Entrena con 3 semillas en jun–jul y evalúa en agosto y en confirmación de septiembre."""
    auc_ago, ap_ago, auc_sep, ap_sep = [], [], [], []

    X_tr, y_tr = X_train_full.loc[m_entrena], y.loc[m_entrena]
    X_ag, y_ag = X_eval_full.loc[m_agosto], y.loc[m_agosto]
    X_se, y_se = X_eval_full.loc[m_septiembre], y.loc[m_septiembre]

    for semilla in SEMILLAS:
        modelo = HistGradientBoostingClassifier(**HIPERPARAMETROS, random_state=semilla)
        modelo.fit(X_tr, y_tr)

        p_ag = modelo.predict_proba(X_ag)[:, 1]
        auc_ago.append(float(roc_auc_score(y_ag, p_ag)))
        ap_ago.append(float(average_precision_score(y_ag, p_ag)))

        p_se = modelo.predict_proba(X_se)[:, 1]
        auc_sep.append(float(roc_auc_score(y_se, p_se)))
        ap_sep.append(float(average_precision_score(y_se, p_se)))

    return {
        "auc_agosto": float(np.mean(auc_ago)),
        "auc_agosto_std": float(np.std(auc_ago)),
        "ap_agosto": float(np.mean(ap_ago)),
        "ap_agosto_std": float(np.std(ap_ago)),
        "auc_septiembre": float(np.mean(auc_sep)),
        "auc_septiembre_std": float(np.std(auc_sep)),
        "ap_septiembre": float(np.mean(ap_sep)),
        "ap_septiembre_std": float(np.std(ap_sep)),
    }


def graficar_resultados(tabla: pd.DataFrame, salida: Path) -> None:
    """Genera la gráfica principal del proyecto comparando las 5 configuraciones."""
    etiquetas = [
        "0\nSolo\ntransacción",
        "A\nTabla completa\n(prometido)",
        "A en\nproducción\n(realidad)",
        "B\nVentanas\nsin demora",
        "C\nVentanas 7d\n(honesto)",
    ]
    colores = ["#6C757D", "#E63946", "#B5172D", "#F4A261", "#2A9D8F"]

    x = np.arange(len(tabla))
    ancho = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    for ax, col_ago, col_sep, titulo, ylabel in [
        (axes[0], "auc_agosto", "auc_septiembre", "ROC-AUC (agosto vs. confirmación sep)", "ROC-AUC"),
        (
            axes[1],
            "ap_agosto",
            "ap_septiembre",
            "Precisión media / AP (agosto vs. confirmación sep)",
            "Precisión media (AP)",
        ),
    ]:
        vals_ago = tabla[col_ago].to_numpy()
        vals_sep = tabla[col_sep].to_numpy()

        b_ago = ax.bar(
            x - ancho / 2,
            vals_ago,
            ancho,
            color=colores,
            alpha=0.92,
            edgecolor="white",
            label="Prueba agosto (8–31 ago)",
        )
        b_sep = ax.bar(
            x + ancho / 2,
            vals_sep,
            ancho,
            color=colores,
            alpha=0.45,
            edgecolor="#212529",
            linewidth=0.8,
            hatch="//",
            label="Confirmación sep (8–30 sep)",
        )

        for bar in b_ago:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#212529",
            )
        for bar in b_sep:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#495057",
            )

        # Flecha destacando la caída de A prometido -> A en producción (agosto)
        y_a = float(vals_ago[1])
        y_ap = float(vals_ago[2])
        caida = y_a - y_ap
        offset_texto = 0.25 if col_ago == "auc_agosto" else 0.34
        ax.annotate(
            f"−{caida:.3f}\nen producción",
            xy=(2 - ancho / 2, y_ap + 0.08),
            xytext=(2.0, y_ap + offset_texto),
            arrowprops={"arrowstyle": "->", "color": "#B5172D", "lw": 1.6},
            fontsize=8.8,
            fontweight="bold",
            color="#B5172D",
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF5F5", "edgecolor": "#E63946", "alpha": 0.95},
        )

        ax.set_xticks(x)
        ax.set_xticklabels(etiquetas, fontsize=9)
        ax.set_ylim(0, 1.13)
        ax.set_title(titulo, fontsize=11.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    # Leyenda limpia compartida para barra sólida vs rayada
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="#495057", alpha=0.92, label="Prueba: agosto (8–31 ago)"),
        Patch(facecolor="#495057", alpha=0.45, edgecolor="#212529", hatch="//", label="Confirmación: septiembre (8–30 sep)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=9.5)

    fig.suptitle(
        "Impacto de la fuga temporal: lo prometido en cuaderno vs. lo entregado en producción",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(salida, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    df = pd.read_parquet("data/transacciones.parquet")
    y = df["TX_FRAUD"]

    # Partición temporal estricta
    m_entrena = (df["TX_DATETIME"] >= "2018-06-01") & (df["TX_DATETIME"] < "2018-08-01")
    m_agosto = (df["TX_DATETIME"] >= "2018-08-08") & (df["TX_DATETIME"] < "2018-09-01")
    m_septiembre = (df["TX_DATETIME"] >= "2018-09-08") & (df["TX_DATETIME"] < "2018-10-01")

    print("=== Partición temporal del experimento (Fase 7) ===")
    print(f"Entrenamiento (1 jun–31 jul):  {m_entrena.sum():>7,} filas | fraude: {y[m_entrena].mean()*100:.3f}%")
    print(f"Prueba agosto (8 ago–31 ago):  {m_agosto.sum():>7,} filas | fraude: {y[m_agosto].mean()*100:.3f}%")
    print(f"Confirmación  (8 sep–30 sep):  {m_septiembre.sum():>7,} filas | fraude: {y[m_septiembre].mean()*100:.3f}%")

    print("\nConstruyendo matrices de variables...")
    X_0 = construir_base(df)
    X_A = construir_A_tabla_completa(df, X_0)
    X_A_prod = construir_A_pasado_conocido(df, X_0)
    X_B = construir_variables(df, df, fuentes=FUENTES_SIN_DEMORA, ventanas=VENTANAS)
    X_C = construir_variables(df, df, fuentes=FUENTES, ventanas=VENTANAS)

    configuraciones = [
        ("0", "Solo la transacción", X_0, X_0),
        ("A", "Promedios de toda la tabla (con fuga)", X_A, X_A),
        ("A en producción", "Entrenado con A, evaluado solo con pasado conocido", X_A, X_A_prod),
        ("B", "Ventanas 1/7/30d sin demora de etiqueta", X_B, X_B),
        ("C", "Ventanas 1/7/30d con demora de 7 días (honesto)", X_C, X_C),
    ]

    filas = []
    for clave, desc, X_tr_full, X_ev_full in configuraciones:
        print(f"Evaluando [{clave}] ...")
        metricas = evaluar_configuracion(X_tr_full, X_ev_full, y, m_entrena, m_agosto, m_septiembre)
        filas.append({"clave": clave, "descripcion": desc, **metricas})

    tabla = pd.DataFrame(filas)
    print("\n=== Resultados finales — Fase 7 (promedio de 3 semillas) ===")
    cols_mostrar = ["clave", "auc_agosto", "ap_agosto", "auc_septiembre", "ap_septiembre"]
    print(tabla[cols_mostrar].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ruta_csv = Path("reports/fase7_resultados.csv")
    tabla.to_csv(ruta_csv, index=False)

    ruta_img = Path("reports/fase7_comparacion_modelos.png")
    graficar_resultados(tabla, ruta_img)

    print(f"\nTabla guardada en:   {ruta_csv}")
    print(f"Gráfica guardada en: {ruta_img}")


if __name__ == "__main__":
    main()
