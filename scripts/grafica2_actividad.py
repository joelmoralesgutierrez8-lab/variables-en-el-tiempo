"""Fase 2 — Gráfica 2: Distribución de actividad (transacciones por terminal y por cliente)."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Preparar carpeta de salida y cargar datos
os.makedirs("reports", exist_ok=True)
df = pd.read_parquet("data/transacciones.parquet", columns=["TERMINAL_ID", "CUSTOMER_ID"])

# 2. Calcular total de transacciones por entidad
tx_por_terminal = df.groupby("TERMINAL_ID").size()
tx_por_cliente = df.groupby("CUSTOMER_ID").size()

mediana_terminal = float(np.median(tx_por_terminal.to_numpy()))
mediana_cliente = float(np.median(tx_por_cliente.to_numpy()))

# 3. Imprimir valores de control
print("=== Valores de control — Gráfica 2 (Actividad) ===")
print(
    f"Por terminal -> mediana: {mediana_terminal:.0f} "
    f"(media: {tx_por_terminal.mean():.1f}, mín: {tx_por_terminal.min()}, máx: {tx_por_terminal.max()})"
)
print(
    f"Por cliente  -> mediana: {mediana_cliente:.0f} "
    f"(media: {tx_por_cliente.mean():.1f}, mín: {tx_por_cliente.min()}, máx: {tx_por_cliente.max()})"
)
assert mediana_terminal == 171, f"Mediana por terminal esperada 171, obtenida {mediana_terminal}"
assert mediana_cliente == 347, f"Mediana por cliente esperada 347, obtenida {mediana_cliente}"

# 4. Graficar dos histogramas lado a lado
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

# Histograma por terminal
axes[0].hist(tx_por_terminal, bins=40, color="#2E6F95", alpha=0.85, edgecolor="white")
axes[0].axvline(
    mediana_terminal,
    color="#D62828",
    linestyle="--",
    linewidth=1.8,
    label=f"Mediana = {mediana_terminal:.0f} ({mediana_terminal / 183:.2f} tx/día)",
)
axes[0].set_title("Transacciones por terminal (183 días)")
axes[0].set_xlabel("Total de transacciones por terminal")
axes[0].set_ylabel("Número de terminales")
axes[0].legend(frameon=False)
axes[0].grid(axis="y", linestyle=":", alpha=0.5)
axes[0].spines[["top", "right"]].set_visible(False)

# Histograma por cliente
axes[1].hist(tx_por_cliente, bins=40, color="#457B9D", alpha=0.85, edgecolor="white")
axes[1].axvline(
    mediana_cliente,
    color="#D62828",
    linestyle="--",
    linewidth=1.8,
    label=f"Mediana = {mediana_cliente:.0f} ({mediana_cliente / 183:.2f} tx/día)",
)
axes[1].set_title("Transacciones por cliente (183 días)")
axes[1].set_xlabel("Total de transacciones por cliente")
axes[1].set_ylabel("Número de clientes")
axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.15)
axes[1].legend(frameon=False, loc="upper right")
axes[1].grid(axis="y", linestyle=":", alpha=0.5)
axes[1].spines[["top", "right"]].set_visible(False)

fig.suptitle("Distribución de volumen histórico por entidad", fontsize=13, fontweight="bold")
fig.tight_layout()

ruta_salida = "reports/grafica2_actividad_entidades.png"
fig.savefig(ruta_salida, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Gráfica guardada en: {ruta_salida}")
