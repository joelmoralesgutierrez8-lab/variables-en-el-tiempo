# Variables sin fuga temporal (`pit`)

[![Pruebas automáticas (CI)](https://github.com/joelmoralesgutierrez8-lab/variables-en-el-tiempo/actions/workflows/ci.yml/badge.svg)](https://github.com/joelmoralesgutierrez8-lab/variables-en-el-tiempo/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-14%20pruebas-2A9D8F)
![Estado](https://img.shields.io/badge/Fases%201--7-Completadas-2A9D8F)

Biblioteca ligera en Python (**`pit`** — *point-in-time*) que calcula variables históricas usando **únicamente la información que realmente existía en el instante exacto de cada predicción**, junto con un experimento controlado sobre **1,754,155 transacciones** que mide cuánto ROC-AUC y cuánta Precisión Media (AP) son falsos cuando se introduce fuga temporal.

---

## Índice

1. [Resumen ejecutivo y resultado principal](#1-resumen-ejecutivo-y-resultado-principal)
2. [El problema: los dos tipos de fuga temporal](#2-el-problema-los-dos-tipos-de-fuga-temporal)
3. [Datos, escenarios de fraude y preparación (Fase 1)](#3-datos-escenarios-de-fraude-y-preparación-fase-1)
4. [Exploración y decisiones de diseño (Fase 2)](#4-exploración-y-decisiones-de-diseño-fase-2)
5. [Caer en la trampa: diagnóstico de fuga inicial (Fase 3)](#5-caer-en-la-trampa-diagnóstico-de-fuga-inicial-fase-3)
6. [La biblioteca `pit`: matemáticas, arquitectura y velocidad (Fases 4–6)](#6-la-biblioteca-pit-matemáticas-arquitectura-y-velocidad-fases-46)
7. [Pruebas automáticas, pruebas de mutación y CI (Fase 6)](#7-pruebas-automáticas-pruebas-de-mutación-y-ci-fase-6)
8. [Experimento final: agosto y confirmación en septiembre (Fase 7)](#8-experimento-final-agosto-y-confirmación-en-septiembre-fase-7)
9. [Estructura del repositorio y cómo reproducir desde cero](#9-estructura-del-repositorio-y-cómo-reproducir-desde-cero)
10. [Supuestos, limitaciones y siguiente paso (Fase 8)](#10-supuestos-limitaciones-y-siguiente-paso-fase-8)
11. [Fuentes, datos y referencias](#11-fuentes-datos-y-referencias)

---

## 1. Resumen ejecutivo y resultado principal

En problemas con orden temporal como detección de fraude, **particionar entrenamiento y prueba por fecha no elimina la fuga de datos**: si una variable histórica se calcula con promedios globales o sin respetar la demora real con la que se confirman las etiquetas, el futuro se filtra por las columnas.

Al evaluar el mismo modelo ([`HistGradientBoostingClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html), `max_iter=200`, `learning_rate=0.05`, promedio de 3 semillas) bajo cinco configuraciones controladas:

- **El espejismo (`A` → `A en producción`):** un modelo entrenado con promedios de toda la tabla promete **0.9813 de ROC-AUC** (`0.4189` AP), pero al evaluarse en producción con el pasado realmente conocido cae a **0.7648 ± 0.045 de ROC-AUC** (**−0.2165**; media ± desviación estándar entre 3 semillas) y **0.1453 de Precisión Media** (**−0.2736**), prácticamente igual que no usar ninguna variable histórica (**Clave 0**: `0.1353` AP).
- **La fuga sutil (`B` vs. `C`):** calcular ventanas temporales correctas pero olvidando la demora de 7 días en confirmar el fraude infla artificialmente el rendimiento a **0.9850 de ROC-AUC** y **0.8926 de AP** (+0.0833 AUC y +0.1693 AP de ventaja ilusoria).
- **El modelo honesto (`C`):** entrenado y servido con la biblioteca `pit` (ventanas de 1, 7 y 30 días, demora 0 para montos de cliente y demora 7 días para riesgo de terminal) entrega **0.9017 de ROC-AUC** y **0.7233 de AP** en agosto —confirmado en septiembre con **0.9019 / 0.7278**—, superando al modelo con fuga en producción por **+0.1369 en ROC-AUC** y **5× en Precisión Media**.

### El resultado en ecuaciones

Una variable histórica es válida si solo usa etiquetas que ya se conocían en el instante $t$. Para una entidad $e$, una ventana $w$ y una demora de confirmación $\delta$:

```math
r_e(t; w, \delta) = \frac{\sum_{j \in J} y_j}{|J|},
\qquad
J = \left\lbrace j : e_j = e,\ \ t - \delta - w \le t_j < t - \delta \right\rbrace
```

La diferencia entre lo que el modelo con fuga promete y lo que entrega en producción (agosto) es:

```math
\Delta_{\text{fuga}} = \text{AUC}(A) - \text{AUC}(A_{\text{prod}}) = 0.9813 - 0.7648 = 0.2165
```

Y lo que se infla solo por ignorar la demora de la etiqueta:

```math
\Delta_{\text{demora}} = \text{AUC}(B) - \text{AUC}(C) = 0.9850 - 0.9017 = 0.0833
```

La derivación completa está en la [sección 6](#6-la-biblioteca-pit-matemáticas-arquitectura-y-velocidad-fases-46) y las métricas, en la [sección 8](#8-experimento-final-agosto-y-confirmación-en-septiembre-fase-7).

<p align="center">
  <img src="reports/fase7_comparacion_modelos.png" alt="Comparación de ROC-AUC y Precisión Media para las 5 configuraciones en agosto y septiembre" width="100%" />
</p>

---

## 2. El problema: los dos tipos de fuga temporal

Una variable tiene **fuga temporal** (*temporal data leakage*) cuando usa información que todavía no existía en el momento $t$ de la predicción. En detección de fraude aparecen dos fugas distintas:

**1. Fuga obvia (promedios de toda la tabla).** Agregar con `groupby(...).transform("mean")` sobre el historial completo. Para una transacción $i$ en la terminal $e$, el promedio global incluye la propia etiqueta $y_i$ y todas las transacciones futuras:

```math
\bar{y}_e = \frac{1}{n_e}\left(y_i + \sum_{j \neq i} y_j\right)
```

Aunque $n_e$ sea grande y el peso de $y_i$ sea pequeño (o incluso quitando la propia fila), los fraudes futuros de la misma terminal siguen dentro de la variable.

**2. Fuga sutil (demora en conocer la etiqueta).** La transacción de ayer ya ocurrió, pero todavía nadie sabe si fue fraude porque la confirmación llega días después mediante la queja del cliente, el contracargo o la investigación del banco.

> **Regla fundamental del proyecto:** cada dato tiene dos fechas —**cuándo ocurrió** el evento y **cuándo se conoció**—. Toda variable histórica se corta por la segunda.

### Ejemplo manual de referencia (6 transacciones)

Consideremos una terminal con seis transacciones y el objetivo de predecir la del **día 20**, usando una ventana $w = 7$ días y demora de etiqueta $\delta = 7$ días:

| Día ($t_j$) | Etiqueta ($y_j$) | Tabla completa (fuga) | Ventana 7d sin demora $[13, 20)$ | Ventana correcta $[6, 13)$ | Motivo en la ventana *point-in-time* |
|---:|:---:|:---:|:---:|:---:|---|
| 3 | 1 (fraude) | Sí | No | No | $3 < 6$: fuera por antigüedad |
| 8 | 0 (legítima) | Sí | No | **Sí** | $6 \le 8 < 13$: dentro de ventana y confirmada |
| 11 | 1 (fraude) | Sí | No | **Sí** | $6 \le 11 < 13$: dentro de ventana y confirmada |
| 15 | 1 (fraude) | Sí | Sí *(fuga sutil)* | No | $15 \ge 13$: dentro de los 7 días de demora; aún no confirmada el día 20 |
| **20** | **1 (fraude)** | Sí *(propia fila)* | No | No | $20 \ge 13$: es la propia transacción que se predice |
| 25 | 0 (legítima) | Sí *(futuro)* | No | No | $25 \ge 13$: aún no ocurre el día 20 |

**Con fuga (promedio de toda la tabla).** Entran las seis transacciones:

```math
\bar{y}_e = \frac{1 + 0 + 1 + 1 + 1 + 0}{6} = \frac{4}{6} \approx 0.6667
```

**Con fuga sutil (7 días sin demora).** En $[13, 20)$ solo entra el día 15:

```math
r_e(20; 7, 0) = \frac{1}{1} = 1.0000
```

**Sin fuga (ventana correcta).** El intervalo es $[20 - 7 - 7, 20 - 7) = [6, 13)$ y entran los días 8 y 11:

```math
r_e(20; 7, 7) = \frac{0 + 1}{2} = 0.5000
```

Este cálculo manual sirve como primera prueba unitaria automatizada (`test_ejercicio_a_mano`) en [`tests/test_ventanas.py`](tests/test_ventanas.py).

---

## 3. Datos, escenarios de fraude y preparación (Fase 1)

### Origen de los datos

Se empieza con un conjunto simulado donde los mecanismos generadores de fraude son conocidos con exactitud, para validar la biblioteca `pit` antes de trasladarla a datos reales (Fase 8):

| Conjunto de datos | Fuente | Papel en el proyecto | Detalles clave |
|---|---|---|---|
| **Transacciones simuladas** (*Fraud Detection Handbook*) | [`Fraud-Detection-Handbook/simulated-data-raw`](https://github.com/Fraud-Detection-Handbook/simulated-data-raw) | Construir, probar y evaluar `pit` (Fases 1–7) | 1,754,155 transacciones, 183 días, 0.84% de fraude, cliente y terminal identificados. Descarga abierta sin cuenta |
| **IEEE-CIS Fraud Detection** | [Kaggle `ieee-fraud-detection`](https://www.kaggle.com/c/ieee-fraud-detection) | Repetir `A` vs. `C` en datos reales y probar demoras 0, 7 y 30d (Fase 8) | Requiere cuenta de Kaggle; el tiempo viene en segundos desde una fecha oculta y el cliente se aproxima con columnas de tarjeta |

### Los tres escenarios de fraude en los datos simulados

Según el [Capítulo 3 del *Fraud Detection Handbook*](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html), el fraude se genera mediante tres reglas:

1. **Escenario 1 — Montos altos:** cualquier transacción con `TX_AMOUNT > 220` es fraude (6.7% de los fraudes en agosto).
2. **Escenario 2 — Terminales comprometidas (28 días):** cada día se seleccionan 2 terminales al azar; todas sus transacciones durante los siguientes **28 días** son fraude (63.3% de los fraudes en agosto). Es el escenario que vuelve tan seductora la fuga temporal.
3. **Escenario 3 — Tarjetas robadas (14 días):** cada día se seleccionan 3 clientes al azar; durante **14 días**, un tercio de sus transacciones se multiplican por 5 en monto y se marcan como fraude (30.1% de los fraudes en agosto).

### Preparación segura y controles verificados ([`scripts/preparar_datos.py`](scripts/preparar_datos.py))

> **Nota de seguridad:** los archivos `.pkl` de Python pueden ejecutar código arbitrario al deserializarse. El script descarga el repositorio oficial en un directorio temporal, valida cada `DataFrame`, los une ordenados por `TX_DATETIME` y `TRANSACTION_ID`, guarda un único Parquet (`data/transacciones.parquet`, **34.70 MB**) y elimina los `.pkl` temporales para no volver a abrirlos. La carpeta `data/` está excluida en [`.gitignore`](.gitignore).

| Control de verificación (Fase 1) | Resultado obtenido | Valor esperado |
|---|---:|---:|
| Filas totales | **1,754,155** | 1,754,155 |
| Días distintos | **183** (`2018-04-01` → `2018-09-30`) | 183 |
| Tasa global de fraude | **0.8369%** | ~0.84% |
| Clientes únicos (`CUSTOMER_ID`) | **4,990** | ~5,000 |
| Terminales únicos (`TERMINAL_ID`) | **10,000** | 10,000 |
| Valores nulos | **0** | 0 |

---

## 4. Exploración y decisiones de diseño (Fase 2)

Cada gráfica exploratoria incluye aserciones (`assert`) sobre valores de control y concluye con una regla explícita de modelado bajo la estructura **`[Dato observado] → [Decisión técnica]`**.

### 4.1 Gráfica 1 — Tasa diaria de fraude ([`scripts/grafica1_fraude_dia.py`](scripts/grafica1_fraude_dia.py))

<p align="center">
  <img src="reports/fraude_por_dia.png" alt="Tasa diaria de fraude durante los 183 días mostrando el calentamiento de abril y el corte del 1 de junio" width="95%" />
</p>

- **Controles verificados:** `0.03%` el 1 de abril · `0.59%` promedio en abril · `0.89%` promedio en mayo–septiembre.
- **Conclusión (`[Dato] → [Decisión]`):** La tasa de fraude arranca en **0.03%** el 1 de abril y solo alcanza su nivel estacionario (**~0.89%**) al terminar el mes, porque la simulación inicia sin incidentes previos y los ataques persistentes tardan 14 días (tarjetas robadas) y 28 días (terminales comprometidas) en acumularse → **Excluir abril y mayo de entrenamiento y evaluación**, usándolos únicamente como periodo de calentamiento (*burn-in*) para llenar la ventana máxima de 30 días más los 7 días de demora, e iniciar el entrenamiento el **1 de junio**.

### 4.2 Gráfica 2 — Actividad por terminal y por cliente ([`scripts/grafica2_actividad.py`](scripts/grafica2_actividad.py))

<p align="center">
  <img src="reports/grafica2_actividad_entidades.png" alt="Histogramas de total de transacciones por terminal y por cliente en 183 días" width="95%" />
</p>

- **Controles verificados:** mediana de **171 transacciones por terminal** (media: 175.4; rango: 47–376) y **347 por cliente** (media: 351.5; rango: 1–767).

**Por qué 1 día queda vacío en ~38% y 7 días en ~0.2%.** Una terminal mediana registra $\lambda = 171 / 183 \approx 0.934$ transacciones por día. Bajo un proceso aproximadamente Poisson, la probabilidad de que una ventana de $w$ días quede vacía decae exponencialmente:

```math
P(N_w = 0) = e^{-\lambda w}
```

```math
P(N_1 = 0) \approx e^{-0.934} \approx 0.393
\qquad
P(N_7 = 0) \approx e^{-6.54} \approx 0.0014
```

Medido desde junio: **37.56%** con 1 día y **0.21%** con 7 días. Además, 75.1% de los días-terminal tienen como máximo una transacción.

- **Conclusión (`[Dato] → [Decisión]`):** En una ventana de 1 día el riesgo estimado suele ser indefinido ($0/0$) o de varianza extrema (solo `0.0` o `1.0` cuando $n = 1$) → **(1) Codificar las ventanas vacías ($n = 0$) como `NaN` —nunca como `0`—** para no confundir «ausencia de historia» con «terminal segura» (aprovechando el manejo nativo de `NaN` en `HistGradientBoostingClassifier`); **(2) entregar siempre el conteo `n` junto a cada tasa** para que los árboles ponderen el soporte muestral; y **(3) apoyarse en ventanas más largas de 7 y 30 días** (~6.5 y ~28 tx de mediana por terminal) como señal principal.

### 4.3 Gráfica 3 — Empates en el segundo exacto ([`scripts/grafica3_empates.py`](scripts/grafica3_empates.py))

<p align="center">
  <img src="reports/grafica3_empates_fecha.png" alt="Cantidad de filas que comparten el mismo segundo exacto por terminal y por cliente" width="68%" />
</p>

- **Controles verificados:** **24 filas** en empate por terminal (0.0014%, 12 pares) y **58 filas** por cliente (0.0033%, 29 pares).
- **Conclusión (`[Dato] → [Decisión]`):** Aunque las filas empatadas al segundo son mínimas y por sí solas casi no mueven el AUC, usar `<=` en lugar de `<` en el corte temporal haría que $t_j \le t_i$ se cumpla en el **100% de las filas** ($j = i$), inyectando la propia etiqueta $y_i$ en la variable predictora además de contaminar las transacciones simultáneas → **Imponer la regla estricta $t_j < t_i$** mediante intervalos semiabiertos $[t_i - \delta - w, t_i - \delta)$ con `allow_exact_matches=False` en [`pd.merge_asof`](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html).

---

## 5. Caer en la trampa: diagnóstico de fuga inicial (Fase 3)

Antes de construir la biblioteca libre de fuga, se replicó deliberadamente el error más común en ciencia de datos: particionar bien por fechas, pero construir variables agregadas sobre toda la tabla con `groupby(...).transform(...)` ([`scripts/fase3_con_fuga.py`](scripts/fase3_con_fuga.py)).

### Hipótesis registrada antes de ejecutar la Fase 3

> «Espero que el modelo A dé un AUC de ~0.98 y que sin la fuga baje a ~0.85, porque `terminal_riesgo` promediado sobre los 183 días filtra la propia etiqueta `TX_FRAUD` y los fraudes futuros de las terminales comprometidas durante 28 días; al eliminar esa fuga y respetar la demora de 7 días, el modelo deja de anticipar el inicio de cada ataque y queda acotado a detectar compromisos ya confirmados en el pasado y anomalías de monto por cliente.»

### Resultados del diagnóstico en prueba de agosto (`8–31 ago`, 3 semillas)

| Modelo evaluado en Fase 3 | Variables incluidas | ROC-AUC (agosto) | Precisión media / AP (agosto) |
|---|---|---:|---:|
| **`0`, solo la transacción** | `monto`, `hora`, `fin_semana` | 0.6362 | 0.1353 |
| **`A`, tabla completa (con `terminal_riesgo`)** | Base + `cliente_n`, `cliente_monto_medio`, `terminal_n`, `terminal_riesgo` | **0.9813** | **0.4189** |
| **`A` sin `terminal_riesgo`** | Base + `cliente_n`, `cliente_monto_medio`, `terminal_n` | 0.6662 | 0.2787 |

<p align="center">
  <img src="reports/fase3_alarma_fuga.png" alt="Diagnóstico de fuga en Fase 3: comparación Clave 0 vs Clave A e importancia por permutación" width="95%" />
</p>

### Dos precisiones clave de la Fase 3

1. **La caída de `0.9813 → 0.6662` al quitar `terminal_riesgo` no mide el tamaño puro de la fuga:** al eliminar esa columna se remueve tanto la fuga temporal como su señal legítima, porque el riesgo histórico confirmado de una terminal sí ayuda a predecir. La magnitud real de la fuga se cuantifica en la [Fase 7](#8-experimento-final-agosto-y-confirmación-en-septiembre-fase-7) al contrastar `A` contra `A en producción` y `C`.
2. **Las otras tres columnas sí mueven el desempeño y también miran el futuro:** aunque sin `terminal_riesgo` el ROC-AUC sube solo `+0.0300` (`0.6362 → 0.6662`), la **precisión media se duplica** (`0.1353 → 0.2787`). Además, `cliente_monto_medio` calculado sobre toda la tabla también tiene fuga porque incluye los montos multiplicados por 5 de tarjetas que se roban después.

---

## 6. La biblioteca `pit`: matemáticas, arquitectura y velocidad (Fases 4–6)

### Formulación matemática

**1. Acumulado estrictamente anterior.** Para una entidad $e$ (cliente o terminal) y un valor $x$, se suma todo lo ocurrido antes de $t$, sin incluir $t$:

```math
S_e^{x}(t) = \sum_{j : e_j = e, \ t_j < t} x_j
```

**2. Ventana con demora.** La suma en el intervalo semiabierto $[t - \delta - w, t - \delta)$ es la resta de dos lecturas en los extremos, la misma idea del teorema fundamental del cálculo:

```math
\sum_{j : e_j = e, \ t - \delta - w \le t_j < t - \delta} x_j
= S_e^{x}(t - \delta) - S_e^{x}(t - \delta - w)
```

**3. Conteo y media.** Con $x_j = 1$ se obtiene el conteo $n_e$; con el valor de interés (el monto $m_j$ o la etiqueta $y_j$) se obtiene la suma, y de ahí la media:

```math
n_e(t; w, \delta) = S_e^{1}(t - \delta) - S_e^{1}(t - \delta - w)
```

```math
\bar{x}_e(t; w, \delta) =
\begin{cases}
\dfrac{S_e^{x}(t - \delta) - S_e^{x}(t - \delta - w)}{n_e(t; w, \delta)} & \text{si } n_e(t; w, \delta) > 0 \\[2ex]
\text{NaN} & \text{si } n_e(t; w, \delta) = 0
\end{cases}
```

La demora es $\delta = 0$ para el monto del cliente, que se conoce al instante, y $\delta = 7$ días para el riesgo de la terminal.

**4. Qué contiene el promedio con fuga.** Al predecir la transacción $i$ en el instante $t$, las demás transacciones de la entidad se separan en pasado confirmado $P$, pasado sin confirmar $G$ y futuro $F$:

```math
P = \left\lbrace j : t_j < t - \delta \right\rbrace
\qquad
G = \left\lbrace j : t - \delta \le t_j < t \right\rbrace
\qquad
F = \left\lbrace j \ne i : t_j \ge t \right\rbrace
```

El promedio de toda la tabla mezcla los tres grupos con la propia etiqueta:

```math
\bar{y}_e = \frac{1}{n_e} \left(
\underbrace{\sum_{j \in P} y_j}_{\text{pasado conocido}}
+ \underbrace{\sum_{j \in G} y_j}_{\text{fuga sutil}}
+ \underbrace{y_i}_{\text{propia etiqueta}}
+ \underbrace{\sum_{j \in F} y_j}_{\text{futuro}}
\right)
```

En el ejemplo del día 20, los días 3, 8 y 11 son $P$, el 15 es $G$ y el 25 es $F$:

```math
\bar{y}_e = \frac{(1 + 0 + 1) + 1 + 1 + 0}{6} = \frac{4}{6}
```

Solo el primer término existe en producción. Quitar la propia fila elimina $y_i$, pero deja la fuga sutil y el futuro.

**5. Condición de no fuga.** Sea $E$ la tabla completa y $K_t(E)$ la tabla como se conocía en $t$: solo eventos con $t_j < t$, y etiquetas solo si $t_j < t - \delta$. Una función de variables $\varphi$ no tiene fuga si, para toda consulta $q$ hecha en $t$:

```math
\varphi(q, E) = \varphi(q, K_t(E))
```

El lado izquierdo es el entrenamiento en lote y el derecho, el servicio en producción. Es la igualdad que comprueba `test_en_lote_igual_a_una_por_una`.

**6. Costo.** Con $N$ eventos y $Q$ consultas, el filtro directo recorre la tabla en cada consulta; los acumulados solo ordenan y leen una vez:

```math
T_{\text{filtro}} = O(Q N)
\qquad
T_{\text{acumulados}} = O\big((N + Q) \log (N + Q)\big)
```

### Arquitectura: una sola función para entrenar y servir

Siguiendo el principio descrito por Uber en [*Meet Michelangelo*](https://www.uber.com/en-DE/blog/michelangelo-machine-learning-platform/), tanto el entrenamiento en lote como el servicio transacción por transacción pasan por la **misma función** [`construir_variables(consultas, eventos)`](src/pit/variables.py):

```mermaid
flowchart LR
    E["Tabla de eventos históricos"] --> A["_acumulados (sort + cumcount + cumsum float64)"]
    Q["Consultas (lote de entrenamiento o 1 fila en producción)"] --> B1["_antes_de (t - demora)"]
    Q --> B2["_antes_de (t - demora - ventana)"]
    A --> B1
    A --> B2
    B1 -->|"merge_asof allow_exact_matches=False"| R["Resta de extremos: fin - inicio"]
    B2 -->|"merge_asof allow_exact_matches=False"| R
    R --> O["Restaurar índice original (orden) + NaN si n = 0"]
    O --> X["Matriz de 15 variables point-in-time"]
```

### Detalles de ingeniería que evitan errores silenciosos

| Módulo | Función | Propósito y salvaguarda clave |
|---|---|---|
| [`src/pit/ventanas.py`](src/pit/ventanas.py) | `ventana_lenta` | Filtro directo de referencia para una consulta (~10 ms/consulta; ~5 horas en toda la tabla). Actúa como **oráculo exacto** en las pruebas de la versión rápida. |
| [`src/pit/ventanas.py`](src/pit/ventanas.py) | `_acumulados` | Ordena por fecha y acumula `n` y `s` por entidad. **Convierte `valor` a `float64` antes de `cumsum()`** para prevenir desbordamiento silencioso cuando una etiqueta binaria viene en `int8` (máximo 127). |
| [`src/pit/ventanas.py`](src/pit/ventanas.py) | `_antes_de` y `ventana_rapida` | Usa `pd.merge_asof(..., allow_exact_matches=False)` para imponer `<` estricto y guarda una columna auxiliar `orden` para devolver las filas al orden exacto de `consultas.index`. Procesa **1,754,155 filas en ~3.3 s** (4.59% de `NaN` para terminal 7d/7d, coincidiendo con el control de ~4.6%). |
| [`src/pit/variables.py`](src/pit/variables.py) | `construir_variables` | Calcula las **15 variables** (3 base + 12 históricas) en **11.42 s** para toda la tabla (`(1,754,155, 15)`). Acepta `fuentes` y `ventanas` parametrizables para reutilizarse con distintas demoras (Fases 7 y 8). |

### Catálogo de las 15 variables generadas (`construir_variables`)

| Entidad | Columnas | Ventanas ($w$) | Demora ($\delta$) | % `NaN` en tabla completa | Motivo de la demora |
|---|---|---:|---:|---:|---|
| **Transacción** (3) | `monto`, `hora`, `fin_semana` | — | 0 días | `0.00%` | Conocidas en el instante exacto de la compra |
| **Cliente** (6) | `cliente_n_{1,7,30}d`, `cliente_monto_medio_{1,7,30}d` | 1, 7, 30 días | 0 días | `12.35%` / `0.54%` / `0.29%` *(medias)* | El monto se conoce al instante |
| **Terminal** (6) | `terminal_n_{1,7,30}d`, `terminal_riesgo_{1,7,30}d` | 1, 7, 30 días | 7 días | `40.07%` / `4.59%` / `4.39%` *(riesgos)* | Supuesto del [Handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineFeatureTransformation.html): la etiqueta tarda 7 días en confirmarse |

---

## 7. Pruebas automáticas, pruebas de mutación y CI (Fase 6)

El repositorio incluye **14 pruebas automatizadas** con `pytest`, divididas en **8 pruebas unitarias sintéticas** (ejecutadas automáticamente en cada `push` vía [GitHub Actions](.github/workflows/ci.yml) sin requerir datos locales) y **6 pruebas de integración** marcadas con `@pytest.mark.datos` sobre `data/transacciones.parquet`:

| Archivo de pruebas | Pruebas | Qué garantiza |
|---|---|---|
| [`tests/test_ventanas.py`](tests/test_ventanas.py) | 5 unitarias (CI) | Acierta el ejemplo manual (`n=2`, `media=0.5`), respeta `[inicio, fin)`, excluye la propia fila, devuelve `NaN` sin historia y mantiene invarianza al alterar el futuro. |
| [`tests/test_rapida.py`](tests/test_rapida.py) | 1 unitaria (CI) + 3 de integración | Maneja empates al segundo exacto y verifica que `ventana_rapida` iguala a `ventana_lenta` (`atol=1e-9`) en **400 consultas al azar × 3 configuraciones** sobre 1.75M filas. |
| [`tests/test_variables_sintetico.py`](tests/test_variables_sintetico.py) | 2 unitarias (CI) | Valida las 15 columnas exactas, la invarianza frente a futuro y ventana de 7d sin confirmar, y la igualdad lote vs. una por una sin depender del Parquet. |
| [`tests/test_variables.py`](tests/test_variables.py) | 3 de integración | Sobre el dataset real: (1) alterar el futuro y etiquetas de los últimos 7 días no cambia ninguna variable, (2) **lote = una por una** usando solo la tabla conocida en ese instante, y (3) **prueba negativa**: la variable `terminal_riesgo` de `A` **sí falla** el test de futuro. |

### Verificación por mutación (comprobando que las pruebas vigilan de verdad)

- **Mutación 1 (`< fin` → `<= fin` en `ventana_lenta`):** fallaron **3 pruebas** (`test_incluye_el_inicio_y_excluye_el_final`, `test_no_cuenta_la_propia_transaccion` y `test_sin_historia_da_nan`), demostrando protección estricta en el borde derecho.
- **Mutación 2 (demora `7 → 0` en `FUENTES`):** fallaron **ambas pruebas anti-fuga** (`test_alterar_el_futuro_no_cambia_variables` y `test_en_lote_igual_a_una_por_una`), detectando divergencia inmediata en `terminal_riesgo_1d` en el 58.5% y 46.7% de las consultas respectivamente.

---

## 8. Experimento final: agosto y confirmación en septiembre (Fase 7)

### Partición estrictamente temporal

```mermaid
flowchart LR
    H["Historia / Burn-in<br/>1 abr – 31 may<br/>(583,841 filas)"] --> TR["Entrenamiento<br/>1 jun – 31 jul<br/>(584,546 filas · 0.877%)"]
    TR --> G["Hueco 7d<br/>1 – 7 ago<br/>(67,114 filas)"]
    G --> AG["Prueba Agosto<br/>8 – 31 ago<br/>(229,584 filas · 0.890%)"]
    AG -.->|"Mirada única al final"| SP["Confirmación Septiembre<br/>8 – 30 sep<br/>(220,887 filas · 0.882%)"]
```

Todas las filas se entrenan y evalúan con [`scripts/fase7_experimento.py`](scripts/fase7_experimento.py) usando exactamente los mismos hiperparámetros (`HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05)`) y promediando 3 semillas (`0, 1, 2`).

El hueco garantiza que las etiquetas del final del entrenamiento ya se conocían al empezar la prueba:

```math
\min(t_{\text{prueba}}) \ge \max(t_{\text{entrenamiento}}) + \delta
```

### Métricas

**ROC-AUC.** Probabilidad de que un fraude reciba una puntuación mayor que una transacción legítima, ambas elegidas al azar:

```math
\text{AUC} = P(s^{+} > s^{-}) + \tfrac{1}{2} P(s^{+} = s^{-})
```

**Precisión media (AP).** Promedio de la precisión $P_k$ en cada umbral $k$, ponderado por el aumento del recall $R_k$:

```math
\text{AP} = \sum_{k} (R_k - R_{k-1}) P_k,
\qquad
P_k = \frac{TP_k}{TP_k + FP_k},
\qquad
R_k = \frac{TP_k}{TP_k + FN_k}
```

Un modelo que puntúa al azar obtiene un AUC de 0.5, pero su AP es apenas la proporción de fraude. En agosto:

```math
\text{AP}_{\text{azar}} \approx \pi = \frac{2043}{229584} \approx 0.0089
```

Por eso el AP distingue mejor a los modelos cuando el fraude es tan raro.

### Tabla completa de resultados ([`reports/fase7_resultados.csv`](reports/fase7_resultados.csv))

| Clave | Se entrena con | Se evalúa con | ROC-AUC ago | AP ago | ROC-AUC sep | AP sep | Qué responde |
|---|---|---|---:|---:|---:|---:|---|
| **0** | Solo la transacción (3 vars) | Lo mismo | 0.6362 | 0.1353 | 0.6431 | 0.1307 | ¿Aportan algo las variables históricas? |
| **A** | Promedios/conteos de toda la tabla | Lo mismo (fuga) | 0.9813 | 0.4189 | 0.9782 | 0.4011 | El desempeño inflado que presumirías |
| **A en producción** | Promedios/conteos de toda la tabla | Esas columnas, solo pasado conocido | **0.7648 ± 0.045** | **0.1453** | **0.7666 ± 0.037** | **0.1520** | El desempeño que de verdad entregarías |
| **B** | Ventanas 1/7/30d **sin demora** | Lo mismo (fuga sutil) | 0.9850 | 0.8926 | 0.9851 | 0.9023 | ¿Cuánto infla la fuga sutil de etiquetas? |
| **C** | Ventanas 1/7/30d **con demora 7d** | Lo mismo (**modelo honesto**) | **0.9017** | **0.7233** | **0.9019** | **0.7278** | El modelo honesto utilizable en producción |

### Diferencias en agosto

```math
\begin{aligned}
\text{AUC}(A) - \text{AUC}(A_{\text{prod}}) &= 0.9813 - 0.7648 = 0.2165 \\
\text{AP}(A) - \text{AP}(A_{\text{prod}}) &= 0.4189 - 0.1453 = 0.2736 \\
\text{AUC}(B) - \text{AUC}(C) &= 0.9850 - 0.9017 = 0.0833 \\
\text{AP}(B) - \text{AP}(C) &= 0.8926 - 0.7233 = 0.1693 \\
\text{AUC}(C) - \text{AUC}(A_{\text{prod}}) &= 0.9017 - 0.7648 = 0.1369 \\
\text{AP}(C) \, / \, \text{AP}(A_{\text{prod}}) &= 0.7233 \, / \, 0.1453 \approx 4.98
\end{aligned}
```

**Variación entre semillas.** El ROC-AUC de `A en producción` cambia mucho según la semilla (desviación estándar de 0.045 en agosto y 0.037 en septiembre), mientras que el de los otros cuatro modelos varía 0.0024 o menos. Su caída es grande, pero su valor exacto es incierto: conviene leerlo como 0.765 ± 0.045. Las desviaciones de todas las métricas están en [`reports/fase7_resultados.csv`](reports/fase7_resultados.csv).

### Explicación de cada diferencia

1. **`A` prometido (`0.9813` / `0.4189`) → `A en producción` (`0.7648` / `0.1453`):** la brecha real entre el cuaderno y producción es de **−0.2165 en ROC-AUC** y **−0.2736 en Precisión Media**. Aunque su ROC-AUC de `0.765` podría parecer razonable a simple vista, su Precisión Media (`0.145`) queda prácticamente empatada con el modelo `0` sin historia (`0.135`): con 0.89% de fraude en agosto, eso se traduce en bloquear a demasiados clientes legítimos por cada fraude detectado. La causa es doble: en producción desaparece el futuro y aparece *train-serving skew* (se entrenó con promedios estables de 183 días y en producción recibe acumulados parciales rezagados).
2. **`B` (`0.9850` / `0.8926`) → `C` (`0.9017` / `0.7233`):** cuantifica el efecto puro de la **fuga sutil por ignorar la demora de etiqueta**: **+0.0833 en ROC-AUC** y **+0.1693 en AP** imposibles de obtener en la realidad. Como una terminal comprometida genera fraude durante 28 días seguidos, leer etiquetas sin demora permite a `B` atrapar el compromiso desde el día 2; en producción esas etiquetas aún no están confirmadas.
3. **`A en producción` (`0.7648` / `0.1453`) → `C` (`0.9017` / `0.7233`):** el modelo honesto **gana en ambas métricas**, superando a `A en producción` en **+0.1369 de ROC-AUC** y multiplicando por **5× su Precisión Media**. También supera nuestra hipótesis conservadora de Fase 3 (`~0.85`), porque las ventanas cortas de cliente detectan rápidamente picos de monto por tarjetas robadas mientras que las ventanas de 7 y 30 días de terminal capturan los días 8 a 28 de cada compromiso sin depender de etiquetas futuras.
4. **Confirmación en septiembre (`8–30 sep`):** los promedios de los cinco modelos son muy parecidos a los de agosto (`C`: `0.9019` AUC / `0.7278` AP; `A en producción`: `0.7666` / `0.1520`), sin señales de que el resultado dependa del mes elegido.

---

## 9. Estructura del repositorio y cómo reproducir desde cero

```text
variables-en-el-tiempo/
├── .github/workflows/
│   └── ci.yml                          # Integración continua (pruebas sintéticas en cada push)
├── src/pit/
│   ├── __init__.py                     # Paquete pit
│   ├── ventanas.py                     # ventana_lenta (oráculo) y ventana_rapida (merge_asof)
│   └── variables.py                    # FUENTES, VENTANAS y construir_variables (15 columnas)
├── tests/
│   ├── test_ventanas.py                # 5 pruebas unitarias de bordes, NaN y ejemplo manual
│   ├── test_rapida.py                  # Paridad rápida vs. lenta (400 consultas) y empates
│   ├── test_variables_sintetico.py     # 2 pruebas anti-fuga sintéticas para CI
│   └── test_variables.py               # 3 pruebas anti-fuga y lote vs. uno a uno sobre Parquet
├── scripts/
│   ├── preparar_datos.py               # Fase 1: descarga 183 .pkl -> data/transacciones.parquet
│   ├── grafica1_fraude_dia.py          # Fase 2: tasa diaria de fraude y calentamiento
│   ├── grafica2_actividad.py           # Fase 2: histogramas por terminal y cliente
│   ├── grafica3_empates.py             # Fase 2: empates en el segundo exacto
│   ├── fase3_con_fuga.py               # Fase 3: diagnóstico de la trampa (Modelo A)
│   └── fase7_experimento.py            # Fase 7: experimento completo de las 5 filas (ago + sep)
├── reports/
│   ├── fraude_por_dia.png              # Gráfica 1 (Fase 2)
│   ├── grafica2_actividad_entidades.png# Gráfica 2 (Fase 2)
│   ├── grafica3_empates_fecha.png      # Gráfica 3 (Fase 2)
│   ├── fase3_alarma_fuga.png           # Diagnóstico de fuga (Fase 3)
│   ├── fase7_comparacion_modelos.png   # Gráfica principal (Fase 7)
│   └── fase7_resultados.csv            # Métricas numéricas exactas (Fase 7)
├── data/                               # Ignorada por Git (se descarga localmente)
├── pyproject.toml                      # Metadatos del paquete, dependencias y marcadores pytest
└── README.md
```

### Reproducción paso a paso

```bash
# 1. Clonar el repositorio y crear el entorno virtual (Python >= 3.11)
git clone https://github.com/joelmoralesgutierrez8-lab/variables-en-el-tiempo.git
cd variables-en-el-tiempo
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Fase 1: descargar los 183 archivos simulados y generar data/transacciones.parquet
python scripts/preparar_datos.py

# 3. Ejecutar la suite completa de pruebas (14 pruebas: unitarias + Parquet)
python -m pytest -v

#    (O solo las 8 pruebas unitarias rápidas sin descargar datos)
python -m pytest -m "not datos" -v

# 4. Fase 2: regenerar las 3 gráficas exploratorias en reports/
python scripts/grafica1_fraude_dia.py
python scripts/grafica2_actividad.py
python scripts/grafica3_empates.py

# 5. Fase 3: ejecutar el diagnóstico de fuga inicial (Clave 0, A y A sin terminal_riesgo)
python scripts/fase3_con_fuga.py

# 6. Fase 7: reproducir la tabla y gráfica principal de las 5 filas (agosto y septiembre)
python scripts/fase7_experimento.py
```

---

## 10. Supuestos, limitaciones y siguiente paso (Fase 8)

- **Demora fija de 7 días:** esta versión supone que toda etiqueta de fraude tarda exactamente 7 días en confirmarse (mismo supuesto que el [*Fraud Detection Handbook*](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineFeatureTransformation.html)). En la práctica cada caso tarda un tiempo distinto; la evolución natural es guardar un esquema bitemporal `(fecha_evento, fecha_confirmacion)` y cortar por `fecha_confirmacion < momento`.
- **Regularidad de los datos simulados:** el patrón de terminales comprometidas durante exactamente 28 días amplifica la magnitud de la caída en producción respecto a un banco real, donde los ataques son más irregulares.
- **Siguiente paso — Fase 8 (datos reales [IEEE-CIS](https://www.kaggle.com/c/ieee-fraud-detection)):** repetir el contraste `A` vs. `C` sobre transacciones reales de Kaggle (aproximando el identificador de cliente con columnas de tarjeta y convirtiendo `TransactionDT`) y medir la sensibilidad a demoras de **0, 7 y 30 días**.

---

## 11. Fuentes, datos y referencias

### Datos
- **Simulated Credit Card Transactions (*Fraud Detection Handbook*):** [github.com/Fraud-Detection-Handbook/simulated-data-raw](https://github.com/Fraud-Detection-Handbook/simulated-data-raw) *(repositorio de origen de los 183 archivos diarios; no se redistribuyen en este repositorio y todo el código de `pit` está escrito desde cero)*.
- **IEEE-CIS Fraud Detection (Kaggle — Fase 8):** [kaggle.com/c/ieee-fraud-detection](https://www.kaggle.com/c/ieee-fraud-detection).

### Artículos técnicos y marco conceptual
- **Fraud Detection Handbook (Le Borgne et al.) — Capítulo 3, simulación de transacciones:** [Simulated Dataset](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).
- **Fraud Detection Handbook — Capítulo 3, transformación de variables y demora de 7 días:** [Baseline Feature Transformation](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineFeatureTransformation.html).
- **Uber Engineering — *Meet Michelangelo: Uber's Machine Learning Platform*:** [uber.com/en-DE/blog/michelangelo-machine-learning-platform](https://www.uber.com/en-DE/blog/michelangelo-machine-learning-platform/) *(paridad entre variables de entrenamiento y servicio en un feature store)*.

### Documentación técnica y bibliografía
- **pandas `merge_asof`:** [pandas.pydata.org/docs/reference/api/pandas.merge_asof.html](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html).
- **scikit-learn `HistGradientBoostingClassifier`:** [scikit-learn.org/.../HistGradientBoostingClassifier.html](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
- **Wes McKinney — *Python for Data Analysis* (3.ª ed., edición abierta):** [wesmckinney.com/book](https://wesmckinney.com/book/) *(series de tiempo y ventanas móviles en pandas)*.
- **Foster Provost & Tom Fawcett — *Data Science for Business* (O'Reilly):** [oreilly.com/library/view/data-science-for/9781449374273](https://www.oreilly.com/library/view/data-science-for/9781449374273/) *(fuga de datos en preparación de variables)*.
