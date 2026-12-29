from __future__ import annotations

import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

REPO_ZIP_URL = "https://github.com/Fraud-Detection-Handbook/simulated-data-raw/archive/refs/heads/main.zip"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "transacciones.parquet"


def descargar_y_unir(salida: Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    """Descarga el archivo ZIP del repositorio oficial, une los 183 .pkl y guarda un Parquet."""
    salida.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fdh_raw_") as tmpdir:
        tmp_path = Path(tmpdir)
        zip_path = tmp_path / "simulated-data-raw.zip"

        print(f"Descargando {REPO_ZIP_URL} ...")
        urllib.request.urlretrieve(REPO_ZIP_URL, zip_path)

        with zipfile.ZipFile(zip_path) as zf:
            pkl_members = sorted(
                m for m in zf.namelist() if m.endswith(".pkl") and "/data/" in m
            )
            if not pkl_members:
                pkl_members = sorted(m for m in zf.namelist() if m.endswith(".pkl"))

            print(f"Archivos .pkl encontrados: {len(pkl_members)}")
            frames: list[pd.DataFrame] = []
            for member in pkl_members:
                extracted = Path(zf.extract(member, path=tmp_path))
                contenido = pd.read_pickle(extracted)
                if not isinstance(contenido, pd.DataFrame):
                    raise TypeError(
                        f"Se esperaba un DataFrame en {member}, "
                        f"se obtuvo {type(contenido).__name__}"
                    )
                frames.append(contenido)

    df = pd.concat(frames, ignore_index=True)
    df["TX_DATETIME"] = pd.to_datetime(df["TX_DATETIME"])
    df = df.sort_values(["TX_DATETIME", "TRANSACTION_ID"]).reset_index(drop=True)

    # Tipos compactos y consistentes
    df["TRANSACTION_ID"] = df["TRANSACTION_ID"].astype("int64")
    df["CUSTOMER_ID"] = df["CUSTOMER_ID"].astype("int64")
    df["TERMINAL_ID"] = df["TERMINAL_ID"].astype("int64")
    df["TX_AMOUNT"] = df["TX_AMOUNT"].astype("float64")
    df["TX_TIME_SECONDS"] = df["TX_TIME_SECONDS"].astype("int64")
    df["TX_TIME_DAYS"] = df["TX_TIME_DAYS"].astype("int64")
    df["TX_FRAUD"] = df["TX_FRAUD"].astype("int8")
    df["TX_FRAUD_SCENARIO"] = df["TX_FRAUD_SCENARIO"].astype("int8")

    df.to_parquet(salida, index=False)
    print(f"Guardado en: {salida} ({salida.stat().st_size / (1024 * 1024):.2f} MB)")
    return df


def verificar_datos(path: Path = DEFAULT_OUTPUT) -> None:
    """Imprime un resumen de verificación contra los valores esperados de la guía."""
    df = pd.read_parquet(path)
    n_filas = len(df)
    fecha_min = df["TX_DATETIME"].min()
    fecha_max = df["TX_DATETIME"].max()
    n_dias = df["TX_DATETIME"].dt.normalize().nunique()
    tasa_fraude = float(df["TX_FRAUD"].to_numpy().mean()) * 100
    n_clientes = df["CUSTOMER_ID"].nunique()
    n_terminales = df["TERMINAL_ID"].nunique()
    nulos = int(df.isna().sum().sum())

    print("\n=== Verificación Fase 1 ===")
    print(f"Filas:            {n_filas:,} (esperado: 1,754,155)")
    print(f"Días distintos:   {n_dias} (esperado: 183)")
    print(f"Rango de fechas:  {fecha_min} -> {fecha_max}")
    print(f"Tasa de fraude:   {tasa_fraude:.4f}% (esperado: ~0.84%)")
    print(f"Clientes únicos:  {n_clientes:,}")
    print(f"Terminales únicos:{n_terminales:,}")
    print(f"Valores nulos:    {nulos}")
    print("\nColumnas y tipos:")
    print(df.dtypes.to_string())

    assert n_filas == 1_754_155, (
        f"Se esperaban 1,754,155 filas, se obtuvieron {n_filas}"
    )
    assert n_dias == 183, f"Se esperaban 183 días, se obtuvieron {n_dias}"
    assert abs(tasa_fraude - 0.84) < 0.02, (
        f"Tasa de fraude inesperada: {tasa_fraude:.4f}%"
    )
    print("\nOK: Todos los controles de la Fase 1 coinciden con la guía.")


if __name__ == "__main__":
    descargar_y_unir()
    verificar_datos()
