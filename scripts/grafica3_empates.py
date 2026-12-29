"""Fase 2 — Gráfica 3: Empates de fecha (mismo segundo exacto por terminal y por cliente)."""

import os

import matplotlib.pyplot as plt
import pandas as pd

# 1. Preparar carpeta de salida y cargar datos
os.makedirs("reports", exist_ok=True)
df = pd.read_parquet(
    "data/transacciones.parquet",
    columns=["TERMINAL_ID", "CUSTOMER_ID", "TX_DATETIME"],
)
total_filas = len(df)

# 2. Contar filas involucradas en empates de segundo exacto por entidad
empates_terminal = int(df.duplicated(["TERMINAL_ID", "TX_DATETIME"], keep=False).sum())
empates_cliente = int(df.duplicated(["CUSTOMER_ID", "TX_DATETIME"], keep=False).sum())

# 3. Imprimir valores de control
print("=== Valores de control — Gráfica 3 (Empates de fecha) ===")
print(
    f"Misma terminal y mismo segundo: {empates_terminal} filas "
    f"({empates_terminal / total_filas * 100:.4f}% del total)"
)
print(
    f"Mismo cliente y mismo segundo:  {empates_cliente} filas "
    f"({empates_cliente / total_filas * 100:.4f}% del total)"
)
assert empates_terminal == 24, f"Empates por terminal esperados 24, obtenidos {empates_terminal}"
assert empates_cliente == 58, f"Empates por cliente esperados 58, obtenidos {empates_cliente}"

# 4. Graficar barras comparativas
categorias = ["Misma terminal\n(TERMINAL_ID + TX_DATETIME)", "Mismo cliente\n(CUSTOMER_ID + TX_DATETIME)"]
valores = [empates_terminal, empates_cliente]
colores = ["#E76F51", "#F4A261"]

fig, ax = plt.subplots(figsize=(7.5, 4.8))
barras = ax.bar(categorias, valores, color=colores, width=0.5, edgecolor="white")

for barra, valor in zip(barras, valores):
    pct = valor / total_filas * 100
    ax.text(
        barra.get_x() + barra.get_width() / 2,
        valor + 1.5,
        f"{valor} filas\n({pct:.4f}%)",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

ax.set_title("Filas con empate en el segundo exacto (TX_DATETIME)", fontsize=12, fontweight="bold")
ax.set_ylabel("Número de filas en empate")
ax.set_ylim(0, max(valores) * 1.25)
ax.grid(axis="y", linestyle=":", alpha=0.5)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
ruta_salida = "reports/grafica3_empates_fecha.png"
fig.savefig(ruta_salida, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Gráfica guardada en: {ruta_salida}")
