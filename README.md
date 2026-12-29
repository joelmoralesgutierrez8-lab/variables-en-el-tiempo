# Variables sin fuga temporal (`pit`)

Proyecto 119: biblioteca pequeña para calcular variables históricas (*point-in-time*) usando únicamente información disponible en el instante de la predicción, y experimento para medir cuánto AUC se infla por fuga temporal.

## Fase 3 — Hipótesis y resultados con fuga

> «Espero que el modelo A dé un AUC de ~0.98 y que sin la fuga baje a ~0.85, porque `terminal_riesgo` promediado sobre los 183 días filtra la propia etiqueta `TX_FRAUD` y los fraudes futuros de las terminales comprometidas durante 28 días; al eliminar esa fuga y respetar la demora de 7 días, el modelo deja de anticipar el inicio de cada ataque y queda acotado a detectar compromisos ya confirmados en el pasado y anomalías de monto por cliente.»

### Resultados en prueba de agosto (8–31 ago, 3 semillas)

| Modelo | ROC-AUC | Precisión media (AP) |
|---|---:|---:|
| `0`, solo la transacción | 0.6362 | 0.1353 |
| `A`, tabla completa (con `terminal_riesgo`) | 0.9813 | 0.4189 |
| `A` sin `terminal_riesgo` (solo montos y conteos) | 0.6662 | 0.2787 |

### Notas de interpretación (Fase 3)

- **La caída al quitar `terminal_riesgo` (0.9813 → 0.6662) no equivale al tamaño de la fuga:** al eliminar esa columna se quita tanto la fuga temporal como su señal legítima, ya que el riesgo histórico confirmado de una terminal sí aporta información predictiva. El tamaño real de la fuga se medirá en la Fase 7 al comparar `terminal_riesgo` de tabla completa contra su versión correcta (*point-in-time*).
- **Las otras tres columnas sí mueven el desempeño y también tienen fuga:** aunque sin `terminal_riesgo` el ROC-AUC sube solo +0.0300 (0.6362 → 0.6662), la **precisión media (AP) se duplica**, de 0.1353 a 0.2787. Además, `cliente_monto_medio` calculado sobre toda la tabla también mira el futuro, porque incorpora los montos multiplicados por 5 de tarjetas que son robadas posteriormente.
