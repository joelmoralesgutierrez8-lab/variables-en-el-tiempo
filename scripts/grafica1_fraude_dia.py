"""Fase 2 — Gráfica 1: Tasa de fraude por día (calentamiento en abril vs. régimen estacionario)."""

import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# 1. Preparar carpeta de salida y cargar datos
os.makedirs("reports", exist_ok=True)
df = pd.read_parquet("data/transacciones.parquet", columns=["TX_DATETIME", "TX_FRAUD"])

# 2. Calcular tasa diaria de fraude (%)
diario = (
    df.assign(fecha=df["TX_DATETIME"].dt.normalize())
    .groupby("fecha")["TX_FRAUD"]
    .agg(transacciones="size", fraudes="sum", tasa="mean")
)
diario["tasa_pct"] = diario["tasa"] * 100

tasa_abr1 = float(diario.loc["2018-04-01", "tasa_pct"])
promedio_abril = float(diario.loc["2018-04-01":"2018-04-30", "tasa_pct"].mean())
promedio_may_sep = float(diario.loc["2018-05-01":"2018-09-30", "tasa_pct"].mean())

# 3. Imprimir valores de control
print("=== Valores de control — Gráfica 1 (Fraude por día) ===")
print(f"1 de abril de 2018:           {tasa_abr1:.2f}% (esperado: ~0.03%)")
print(f"Promedio abril (calentam.):   {promedio_abril:.2f}%")
print(f"Promedio mayo–septiembre:     {promedio_may_sep:.2f}% (esperado: ~0.89%)")
assert abs(tasa_abr1 - 0.03) < 0.01, f"Tasa del 1 de abril inesperada: {tasa_abr1:.4f}%"
assert abs(promedio_may_sep - 0.89) < 0.03, f"Promedio may-sep inesperado: {promedio_may_sep:.4f}%"

# 4. Graficar serie diaria
fig, ax = plt.subplots(figsize=(11, 4.8))

# Sombreado del periodo de calentamiento (abril y mayo)
ax.axvspan(
    pd.Timestamp("2018-04-01"),
    pd.Timestamp("2018-06-01"),
    color="#E9ECEF",
    alpha=0.8,
    label="Historia / burn-in (abril–mayo)",
)

# Serie diaria y media móvil de 7 días para visualizar la tendencia
ax.plot(
    diario.index,
    diario["tasa_pct"],
    color="#2E6F95",
    linewidth=1.1,
    alpha=0.7,
    label="Tasa diaria de fraude",
)
ax.plot(
    diario.index,
    diario["tasa_pct"].rolling(7, min_periods=1).mean(),
    color="#1D3557",
    linewidth=2.0,
    label="Media móvil (7 días)",
)

# Referencia del promedio estacionario (mayo–septiembre) y corte de entrenamiento
ax.axhline(
    promedio_may_sep,
    color="#D62828",
    linestyle="--",
    linewidth=1.4,
    label=f"Promedio mayo–septiembre ({promedio_may_sep:.2f}%)",
)
ax.axvline(
    pd.Timestamp("2018-06-01"),
    color="#2A9D8F",
    linestyle="-.",
    linewidth=1.6,
    label="Inicio de entrenamiento (1 jun)",
)

# Anotación del día 1
ax.annotate(
    f"1 abr: {tasa_abr1:.2f}%",
    xy=(pd.Timestamp("2018-04-01"), tasa_abr1),
    xytext=(pd.Timestamp("2018-04-08"), 0.12),
    arrowprops={"arrowstyle": "->", "color": "#495057"},
    fontsize=9.5,
    fontweight="bold",
    color="#212529",
)

ax.set_title("Tasa diaria de fraude en las transacciones simuladas (183 días)", fontsize=12.5, fontweight="bold")
ax.set_xlabel("Fecha")
ax.set_ylabel("Porcentaje de transacciones fraudulentas (%)")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_ylim(0, max(float(diario["tasa_pct"].max()) * 1.18, 1.3))
ax.grid(axis="y", linestyle=":", alpha=0.5)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)

fig.tight_layout()
ruta_salida = "reports/fraude_por_dia.png"
fig.savefig(ruta_salida, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Gráfica guardada en: {ruta_salida}")
