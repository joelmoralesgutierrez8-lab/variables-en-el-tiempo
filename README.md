# Variables sin fuga temporal (`pit`)

[![Pruebas automáticas (CI)](https://github.com/joelmoralesgutierrez8-lab/variables-en-el-tiempo/actions/workflows/ci.yml/badge.svg)](https://github.com/joelmoralesgutierrez8-lab/variables-en-el-tiempo/actions/workflows/ci.yml)

Biblioteca pequeña en Python para calcular variables históricas (*point-in-time*) usando únicamente la información que realmente existía en el instante de la predicción, acompañada de un experimento controlado que cuantifica cuánto ROC-AUC y Precisión Media (AP) son falsos cuando se introduce fuga temporal.

---

## Resumen ejecutivo

En detección de fraude, separar entrenamiento y prueba por fecha **no evita la fuga temporal** si las variables se agregan mirando el futuro o etiquetas aún no confirmadas.

Al evaluar el mismo modelo (`HistGradientBoostingClassifier`, 3 semillas) sobre 1.75 millones de transacciones con partición estrictamente temporal:

- Un modelo entrenado con promedios sobre toda la tabla (**Clave A**) promete **0.9813 de ROC-AUC** (`0.4189` AP), pero al pasar a producción con solo el pasado conocido (**A en producción**) se desploma a **0.7648 de ROC-AUC** (`−0.2165`) y **0.1453 de Precisión Media** (`−0.2736`), quedando casi igual que un modelo sin ninguna historia (**Clave 0**: `0.1353` AP).
- Un modelo con ventanas móviles que ignora la demora en confirmar etiquetas (**Clave B**, fuga sutil) infla artificialmente el desempeño a **0.9850 de ROC-AUC** y **0.8926 de AP**.
- El modelo honesto construido con `pit` (**Clave C**, ventanas de 1, 7 y 30 días respetando 7 días de demora en etiquetas de fraude) entrega **0.9017 de ROC-AUC** y **0.7233 de AP** en prueba de agosto —y lo confirma en septiembre con **0.9019 / 0.7278**—, superando al modelo con fuga en producción por **+0.1369 en ROC-AUC** y **5× en Precisión Media**.

![Comparación de las 5 configuraciones en agosto y septiembre](reports/fase7_comparacion_modelos.png)

---

## 1. El problema: dos formas de fuga temporal

Una variable tiene **fuga temporal** (*temporal data leakage*) cuando incorpora información que no estaba disponible en el momento exacto $t$ en que el modelo habría tenido que decidir.

Existen dos tipos de fuga:

1. **Fuga obvia (agregación sobre toda la tabla):** calcular promedios o conteos por entidad con `groupby().transform("mean")` sobre el conjunto completo. Para una transacción $i$ de la terminal $e$, el promedio global contiene la propia etiqueta $y_i$ y todas las transacciones futuras:

   $$\bar{y}_e = \frac{1}{n_e}\left(y_i + \sum_{j \neq i} y_j\right)$$

   Incluso eliminando la propia fila $y_i$, los fraudes futuros de la misma terminal siguen contaminando la variable.
2. **Fuga sutil (demora de etiqueta):** aunque una transacción anterior haya ocurrido hace 2 días, todavía nadie sabe si fue fraude hasta que llega la queja del cliente o concluye la investigación del banco.

> **Principio rector:** cada registro tiene dos fechas —**cuándo ocurrió** el evento y **cuándo se conoció** el dato—. Toda variable histórica debe cortarse por la segunda.

### Ejemplo resuelto a mano (caso base de las pruebas unitarias)

Supongamos una terminal con seis transacciones y deseamos predecir la del **día 20** con una ventana $w = 7$ días y demora de etiqueta $\delta = 7$ días:

| Día ($t_j$) | Etiqueta ($y_j$) | Tabla completa (fuga) | Ventana $[6, 13)$ sin fuga | Motivo en ventana *point-in-time* |
|---:|:---:|:---:|:---:|---|
| 3 | 1 (fraude) | Sí | No | $3 < 6$: fuera por antigüedad |
| 8 | 0 (legítima) | Sí | **Sí** | $6 \le 8 < 13$: dentro de ventana y confirmada |
| 11 | 1 (fraude) | Sí | **Sí** | $6 \le 11 < 13$: dentro de ventana y confirmada |
| 15 | 1 (fraude) | Sí | No | $15 \ge 13$: dentro de los 7 días de demora (etiqueta aún desconocida el día 20) |
| **20** | **1 (fraude)** | Sí | No | $20 \ge 13$: propia transacción a predecir |
| 25 | 0 (legítima) | Sí | No | $25 \ge 13$: evento futuro |

- **Con fuga (toda la tabla):** $\frac{4}{6} = \frac{2}{3} \approx 0.6667$ (66.67%).
- **Sin fuga (intervalo $[20 - 7 - 7,\; 20 - 7) = [6, 13)$):** $n = 2$, fraudes $= 1$, riesgo $= \frac{1}{2} = 0.5000$ (50.00%).

---

## 2. Diseño matemático y arquitectura de `pit`

### Resta de acumulados estrictos

Para una entidad $e$ (cliente o terminal), se define el acumulado de $x$ **estrictamente antes** de $t$:

$$S_e(t) = \sum_{i:\; e_i = e,\; t_i < t} x_i$$

Con demora $\delta$ y ventana $w$, la suma en el intervalo semiabierto $[t - \delta - w,\; t - \delta)$ se obtiene como la resta de dos lecturas acumuladas (análogo discreto del teorema fundamental del cálculo):

$$\text{suma}_e(t;\, w, \delta) = S_e(t - \delta) - S_e(t - \delta - w)$$

- Con $x_i = 1$ se obtiene el conteo $n$; con $x_i = y_i$ se obtiene el total de fraudes $s$; y la tasa de riesgo es $s / n$ cuando $n > 0$.

### Decisiones clave de implementación (`src/pit/ventanas.py` y `src/pit/variables.py`)

- **Oráculo lento + motor rápido:** `ventana_lenta` filtra directamente cada consulta (~10 ms/consulta; ~5 horas para 1.75M filas) y sirve como juez exacto en pruebas. `ventana_rapida` precalcula acumulados por entidad y usa `pd.merge_asof(..., allow_exact_matches=False)`, procesando las 1,754,155 filas en **~3 s por variable** (**11.4 s** para la matriz completa de 15 columnas).
- **Desigualdad estricta (`<`):** `allow_exact_matches=False` impide que una fila lea su propia etiqueta o eventos ocurridos en el mismo segundo exacto.
- **Preservación de orden:** como `merge_asof` exige ordenar por fecha, `_antes_de` guarda una columna auxiliar `orden` para devolver cada fila a su índice original sin desalineaciones silenciosas.
- **Protección contra desbordamiento de `int8`:** en `_acumulados`, los valores se convierten a `float64` antes de `cumsum()`, evitando desbordamientos silenciosos cuando una columna binaria almacenada como `int8` (como `TX_FRAUD`) supera 127 acumulados por entidad.
- **Sin historia es `NaN`, nunca `0`:** cuando $n = 0$, la media devuelve `float("nan")`. Rellenar con `0` confundiría «entidad sin observaciones recientes» con «entidad probadamente segura». `HistGradientBoostingClassifier` maneja `NaN` de forma nativa.
- **Una sola función para entrenar y servir:** `construir_variables(consultas, eventos)` genera exactamente las mismas **15 columnas** tanto en entrenamiento por lote como al servir una transacción individual, evitando *train-serving skew*.

### Las 15 variables del modelo honesto (`C`)

| Entidad | Variables generadas | Ventanas ($w$) | Demora ($\delta$) | Justificación de la demora |
|---|---|---:|---:|---|
| **Transacción** (3) | `monto`, `hora`, `fin_semana` | — | 0 días | Conocidas al instante de la compra |
| **Cliente** (6) | `cliente_n_{w}d`, `cliente_monto_medio_{w}d` | 1, 7 y 30 días | 0 días | El monto de cada compra anterior se registra al instante |
| **Terminal** (6) | `terminal_n_{w}d`, `terminal_riesgo_{w}d` | 1, 7 y 30 días | 7 días | Supuesto del *Fraud Detection Handbook*: la etiqueta `TX_FRAUD` tarda días en confirmarse |

---

## 3. Datos y hallazgos exploratorios (Fases 1 y 2)

Los datos provienen del conjunto simulado público del [*Fraud Detection Handbook*](https://github.com/Fraud-Detection-Handbook/simulated-data-raw) (183 archivos diarios `.pkl` convertidos una sola vez a un Parquet único de 34.7 MB; los `.pkl` temporales se eliminan por seguridad y `data/` está excluida de Git):

- **1,754,155 transacciones** entre el `2018-04-01` y el `2018-09-30` (183 días, 0 valores nulos).
- **4,990 clientes** y **10,000 terminales**.
- **Tasa global de fraude:** `0.8369%`, generada por tres mecanismos: (1) montos mayores a 220, (2) terminales comprometidas durante 28 días y (3) tarjetas robadas durante 14 días (con montos multiplicados por 5).

Cada gráfica exploratoria definió una decisión concreta de modelado (`[Dato observado] → [Decisión]`):

### Gráfica 1 — Fraude por día (`scripts/grafica1_fraude_dia.py`)
![Tasa diaria de fraude](reports/fraude_por_dia.png)
- **Hallazgo → Decisión:** El fraude inicia en **0.03%** el 1 de abril (promedio de 0.59% en abril) y solo se estabiliza en **~0.89%** de mayo a septiembre, porque la simulación arranca sin compromisos activos previos y requiere 14 días (tarjetas robadas) y 28 días (terminales comprometidas) para alcanzar régimen estacionario → **Excluir abril y mayo de entrenamiento y evaluación**, usándolos únicamente como periodo de calentamiento (*burn-in*) para llenar la ventana máxima de 30 días más los 7 días de demora; el entrenamiento inicia el **1 de junio**.

### Gráfica 2 — Actividad por terminal y cliente (`scripts/grafica2_actividad.py`)
![Actividad por entidad](reports/grafica2_actividad_entidades.png)
- **Hallazgo → Decisión:** La mediana es de **171 transacciones por terminal** ($\lambda = 171 / 183 \approx 0.934$ tx/día) y **347 por cliente** (~1.90 tx/día). Bajo un proceso aproximadamente Poisson, la probabilidad de ventana vacía decae exponencialmente con el ancho ($e^{-w\lambda}$): desde junio, la ventana de **1 día** queda vacía en **37.6%** de las filas ($e^{-0.934} \approx 39.3\%$), mientras que la de **7 días** cae a **0.21%** ($e^{-6.54} \approx 0.14\%$) → **Conservar `NaN` cuando $n = 0$ (nunca imputar con `0`), incluir siempre el conteo `n` junto con cada tasa de riesgo y apoyarse en ventanas de 7 y 30 días** como señal principal.

### Gráfica 3 — Empates en el segundo exacto (`scripts/grafica3_empates.py`)
![Empates temporales](reports/grafica3_empates_fecha.png)
- **Hallazgo → Decisión:** Solo existen **24 filas** empatadas al segundo por terminal (0.0014%) y **58** por cliente (0.0033%); sin embargo, usar `<=` en lugar de `<` provocaría que $t_j \le t_i$ se cumpla para el **100% de las filas** ($j = i$), inyectando la propia etiqueta $y_i$ en la variable predictora → **Imponer desigualdad estricta $t_j < t_i$ mediante `allow_exact_matches=False`** y verificarla automáticamente en `pytest`.

---

## 4. Protocolo experimental y resultados (Fases 3 y 7)

### Partición estrictamente temporal (nunca aleatoria)

| Bloque | Fechas | Filas | Tasa de fraude | Papel |
|---|---|---:|---:|---|
| Historia (*burn-in*) | `2018-04-01` – `2018-05-31` | 583,841 | 0.740% | Llenar ventanas de 30d + demora de 7d |
| **Entrenamiento** | `2018-06-01` – `2018-07-31` | 584,546 | 0.877% | Ajuste de los 5 modelos |
| Hueco (*gap*) | `2018-08-01` – `2018-08-07` | 67,114 | 0.881% | Demora real de 7 días al final del entrenamiento |
| **Prueba (agosto)** | `2018-08-08` – `2018-08-31` | 229,584 | 0.890% | Evaluación principal y comparación |
| **Confirmación (septiembre)** | `2018-09-08` – `2018-09-30` | 220,887 | 0.882% | Validación final de una sola mirada |

**Modelo fijo en todas las filas:** `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05)` promediado sobre 3 semillas (`0, 1, 2`).

### Hipótesis registrada en la Fase 3 (antes de construir `pit`)

> «Espero que el modelo A dé un AUC de ~0.98 y que sin la fuga baje a ~0.85, porque `terminal_riesgo` promediado sobre los 183 días filtra la propia etiqueta `TX_FRAUD` y los fraudes futuros de las terminales comprometidas durante 28 días; al eliminar esa fuga y respetar la demora de 7 días, el modelo deja de anticipar el inicio de cada ataque y queda acotado a detectar compromisos ya confirmados en el pasado y anomalías de monto por cliente.»

En la Fase 3 (`scripts/fase3_con_fuga.py`) también se verificó un diagnóstico intermedio en agosto:
- `0` (solo transacción): **0.6362** ROC-AUC | **0.1353** AP
- `A` (tabla completa con `terminal_riesgo`): **0.9813** ROC-AUC | **0.4189** AP
- `A` sin `terminal_riesgo` (solo `cliente_n`, `cliente_monto_medio`, `terminal_n`): **0.6662** ROC-AUC | **0.2787** AP

Dos precisiones importantes de ese diagnóstico: (1) la caída de `0.9813 → 0.6662` al eliminar `terminal_riesgo` **no** equivale al tamaño puro de la fuga, porque también se elimina la señal legítima del historial pasado de la terminal; y (2) las otras tres columnas sí mueven el desempeño (duplican el AP de `0.1353` a `0.2787`) y `cliente_monto_medio` también contiene fuga al promediar montos futuros de tarjetas robadas.

### Resultados finales — Fase 7 (`scripts/fase7_experimento.py`)

| Clave | Se entrena con | Se evalúa con | ROC-AUC ago | AP ago | ROC-AUC sep | AP sep |
|---|---|---|---:|---:|---:|---:|
| **0** | Solo la transacción (3 vars) | Lo mismo | 0.6362 | 0.1353 | 0.6431 | 0.1307 |
| **A** | Promedios/conteos de toda la tabla | Lo mismo (fuga) | 0.9813 | 0.4189 | 0.9782 | 0.4011 |
| **A en producción** | Promedios/conteos de toda la tabla | Esas columnas, solo pasado conocido | **0.7648** | **0.1453** | **0.7666** | **0.1520** |
| **B** | Ventanas 1/7/30d **sin demora** | Lo mismo (fuga sutil) | 0.9850 | 0.8926 | 0.9851 | 0.9023 |
| **C** | Ventanas 1/7/30d **con demora 7d** | Lo mismo (**modelo honesto**) | **0.9017** | **0.7233** | **0.9019** | **0.7278** |

*(Resultados exactos guardados en [`reports/fase7_resultados.csv`](reports/fase7_resultados.csv).)*

### Lectura de cada diferencia

1. **A prometido (`0.9813` / `0.4189`) vs. A en producción (`0.7648` / `0.1453`):** la brecha real de desplegar el modelo con fuga es de **−0.2165 en ROC-AUC** y **−0.2736 en Precisión Media**. Peor aún: aunque su AUC en producción sigue pareciendo aceptable (`0.765`), su Precisión Media (`0.145`) se hunde casi al mismo nivel que el modelo `0` sin historia (`0.135`). Con 0.84% de fraude, eso significa generar una cascada de falsas alarmas sobre clientes legítimos debido tanto a la ausencia de información futura como al *train-serving skew* (se entrenó con promedios estables de 183 días y en producción recibe acumulados parciales más rezagados).
2. **B (`0.9850` / `0.8926`) vs. C (`0.9017` / `0.7233`):** mide con precisión el costo de la **fuga sutil por ignorar la demora de etiqueta**: **+0.0833 en ROC-AUC** y **+0.1693 en Precisión Media** ilusorios. Como una terminal comprometida produce fraudes durante 28 días consecutivos, leer `TX_FRAUD` de los últimos 7 días le permite a `B` detectar el compromiso desde el día 2; en realidad esos 7 primeros días aún no tienen etiquetas confirmadas.
3. **C (`0.9017` / `0.7233`) vs. A en producción (`0.7648` / `0.1453`):** entrenar honestamente con ventanas múltiples (1, 7 y 30 días) y la demora real supera a `A en producción` en **+0.1369 de ROC-AUC** y **5× en Precisión Media**. Además supera nuestra hipótesis conservadora de la Fase 3 (`~0.85`), porque las ventanas cortas de cliente detectan aumentos súbitos de monto (tarjetas robadas) mientras que las ventanas de terminal de 7 y 30 días capturan los días 8 a 28 de cada compromiso sin depender de etiquetas futuras.
4. **Estabilidad agosto vs. septiembre:** todas las métricas se reproducen casi idénticamente en el mes de confirmación (`C`: `0.9017 → 0.9019` AUC y `0.7233 → 0.7278` AP), validando que no hubo sobreajuste al periodo de prueba.

---

## 5. Pruebas automáticas y garantía anti-fuga

La suite de `pytest` (14 pruebas locales; 8 unitarias sintéticas en CI sin depender del Parquet) verifica todas las invariantes de la biblioteca:

- **Exactitud (`tests/test_ventanas.py`, `tests/test_rapida.py`):** acierta el ejemplo manual (`n=2`, `media=0.5`), respeta el intervalo semiabierto `[inicio, fin)`, devuelve `NaN` sin historia, maneja empates en el mismo segundo exacto y verifica que `ventana_rapida` coincide con `ventana_lenta` (tolerancia `1e-9`) en 400 consultas al azar × 3 combinaciones de entidad/ventana/demora.
- **No-fuga y paridad entrenamiento/servicio (`tests/test_variables.py`, `tests/test_variables_sintetico.py`):**
  1. Alterar montos futuros y etiquetas `TX_FRAUD` dentro de la ventana de demora de 7 días no modifica ninguna de las 15 variables.
  2. Calcular en lote sobre toda la tabla produce el mismo resultado bit a bit que calcular una transacción a la vez pasándole únicamente «la tabla tal como se conocía en ese instante».
  3. **Prueba negativa sobre A:** confirma que la variable `terminal_riesgo` de tabla completa sí falla la prueba de alteración del futuro.
- **Verificación por mutación realizada:** al cambiar `< fin` por `<= fin` fallaron 3 pruebas de borde; al cambiar la demora `7 → 0` en `FUENTES` fallaron tanto la prueba de futuro como la de lote vs. una por una (divergencia inmediata en `terminal_riesgo_1d`).

---

## 6. Estructura del repositorio

```text
variables-en-el-tiempo/
├── .github/workflows/ci.yml        # Pruebas unitarias sintéticas automáticas en cada push
├── src/pit/
│   ├── __init__.py
│   ├── ventanas.py                 # ventana_lenta (oráculo) y ventana_rapida (merge_asof)
│   └── variables.py                # FUENTES, VENTANAS y construir_variables (15 columnas)
├── tests/
│   ├── test_ventanas.py            # Pruebas unitarias de bordes, NaN y ejemplo a mano
│   ├── test_rapida.py              # Paridad rápida vs. lenta (400 consultas) y empates
│   ├── test_variables.py           # Pruebas anti-fuga y lote vs. uno a uno sobre Parquet
│   └── test_variables_sintetico.py # Pruebas anti-fuga sintéticas para CI
├── scripts/
│   ├── preparar_datos.py           # Descarga 183 .pkl -> data/transacciones.parquet
│   ├── grafica1_fraude_dia.py      # Fase 2: tasa diaria de fraude y calentamiento
│   ├── grafica2_actividad.py       # Fase 2: histogramas por terminal y cliente
│   ├── grafica3_empates.py         # Fase 2: empates al segundo exacto
│   ├── fase3_con_fuga.py           # Fase 3: diagnóstico del modelo A con fuga
│   └── fase7_experimento.py        # Fase 7: comparación de las 5 filas (ago y sep)
├── reports/                        # Gráficas y CSV de resultados
├── data/                           # Ignorada por Git (descargada localmente)
├── pyproject.toml
└── README.md
```

---

## 7. Cómo reproducir desde cero

```bash
# 1. Clonar el repositorio y crear entorno virtual (Python >= 3.11)
git clone https://github.com/joelmoralesgutierrez8-lab/variables-en-el-tiempo.git
cd variables-en-el-tiempo
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Descargar los 183 archivos simulados y generar data/transacciones.parquet
python scripts/preparar_datos.py

# 3. Ejecutar la suite completa de pruebas (14 pruebas: sintéticas + Parquet)
python -m pytest -v

# (O solo pruebas unitarias rápidas sin descargar datos)
python -m pytest -m "not datos" -v

# 4. Reproducir exploración (Fase 2), fuga inicial (Fase 3) y experimento final (Fase 7)
python scripts/grafica1_fraude_dia.py
python scripts/grafica2_actividad.py
python scripts/grafica3_empates.py
python scripts/fase3_con_fuga.py
python scripts/fase7_experimento.py
```

---

## 8. Supuestos, limitaciones y siguiente paso (Fase 8)

- **Demora fija de 7 días:** esta versión supone que toda etiqueta de fraude tarda exactamente 7 días en confirmarse (mismo supuesto del *Fraud Detection Handbook*). En producción real cada caso tiene su propia fecha de confirmación (reclamo, contracargo o investigación); la mejora natural es almacenar la tabla bitemporal `(fecha_evento, fecha_confirmacion)` y cortar por `fecha_confirmacion < momento`.
- **Regularidad de los datos simulados:** el escenario de terminales comprometidas durante 28 días exactos amplifica la caída al eliminar la fuga. En un entorno bancario real la señal de terminal es más ruidosa y heterogénea.
- **Próximo paso — Fase 8 (datos reales IEEE-CIS):** repetir el contraste entre `A` y `C` sobre el dataset real de Kaggle *IEEE-CIS Fraud Detection* (construyendo un identificador aproximado de cliente a partir de columnas de tarjeta) y medir la sensibilidad del modelo a demoras de **0, 7 y 30 días**.

---

## Referencias

- **Fraud Detection Handbook** (Le Borgne et al.), Capítulo 3 — simulación de transacciones y demora de etiquetas: [GitHub `simulated-data-raw`](https://github.com/Fraud-Detection-Handbook/simulated-data-raw) *(código de este repositorio escrito desde cero; los datos no se redistribuyen)*.
- **Meet Michelangelo** (Uber Engineering) — paridad de variables entre entrenamiento y servicio (*feature store* *point-in-time*).
- **Data Science for Business** (Provost & Fawcett) — fuga de datos (*data leakage*) en preparación de variables.
