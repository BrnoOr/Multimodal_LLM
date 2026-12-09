# Resultados de la etapa 2 (fine-tuning QLoRA, VAL)

> Lo medido en la etapa 2, con su procedencia (run, job, fecha). Protocolo: `docs/metodologia.md` §2.3 y §4;
> decisiones: §6.1. Análisis: `notebooks/03_resultados_etapa2.ipynb`. Comparación válida: entre nuestros 4
> modelos bajo el mismo protocolo, no contra cifras de los papers (modelos de 7B o más) [CLAUDE.md §2].
>
> Estado (23-11-2026): etapa 2 completa en val (humo, grilla, ajuste, val completo de los 4, pérdida de información).
> Test final hecho el 24-11-2026: `docs/resultados_test.md`.

## 1. Prueba de humo (paso 2.0, 20-11-2026)

6 pasos con el lote efectivo, los 4 modelos, NF4 y bf16 (`configs/queues/stage2_smoke.txt`). Los 3 VLM
corrieron en el job `s2_smoke`, con lote 128. En ese job, VL-JEPA dio OOM en NF4 y en bf16 (pidió 2.05 y 4.10 GiB
con ≈ 22 GB ocupados), y por eso **P8 = 64** para los cuatro (`metodologia.md` §6.1). Después corrió VL-JEPA con
lote 64 (job `s2_smoke_vj`). Tabla de `scripts/summarize_train.py` (`runs/_tablas/s2_smoke.csv`):

| Modelo | Precisión | Pérdida paso 1 → 6 | Pico de memoria (GB) | Métrica de selección | Paso 0 | Paso 6 |
|---|---|---|---|---|---|---|
| LLaVA-OV-0.5B | NF4 | 3.77 → 2.03 | 13.08 | `attr_mean` (32 img.) | 0.273 | 0.281 |
| LLaVA-OV-0.5B | bf16 | 3.78 → 1.96 | 12.15 | `attr_mean` | 0.219 | 0.297 |
| InternVL3-1B | NF4 | 4.71 → 1.78 | 14.78 | `attr_mean` | 0.305 | 0.242 |
| InternVL3-1B | bf16 | 4.66 → 1.79 | 12.71 | `attr_mean` | 0.242 | 0.266 |
| Qwen3.5-0.8B-Base | NF4 | 3.94 → 0.97 | 4.73 | `attr_mean` | 0.453 | 0.578 |
| Qwen3.5-0.8B-Base | bf16 | 3.96 → 0.99 | 5.52 | `attr_mean` | 0.484 | 0.586 |
| VL-JEPA | NF4 | 4.47 → 3.65 | 15.73 | InfoNCE val (128 img.) | 5.119 | 3.568 |
| VL-JEPA | bf16 | 4.33 → 3.64 | 21.09 | InfoNCE val | 5.010 | 3.575 |

- **La pérdida baja en los 8 runs.** El resto de las comprobaciones de la cola (capas con LoRA, grupos de LR)
  está en el log de cada run; los VLM en `s2_smoke` (lote 128) y VL-JEPA en `s2_smoke_vj` (lote 64).
- **Memoria:** con lote 64, VL-JEPA queda en 15.7 GB (NF4) y 21.1 GB (bf16). Cumple el criterio de < 22 GB,
  justo en bf16. Los VLM, con sus micro-lotes, quedan entre 4.7 y 14.8 GB.
- **`attr_mean` sobre 32 imágenes** es solo una comprobación de que el pipeline corre (± 0.08 de ruido binomial):
  no indica nada sobre el ajuste. El paso 0 es coherente con el zero-shot de `p1_attributes` de la etapa 1
  (val completo: Qwen3.5 0.416, LLaVA-OV 0.306, InternVL3 0.274).
- **VL-JEPA:** la InfoNCE en val parte por encima del azar (ln 64 ≈ 4.16; coherente con el diagnóstico,
  `resultados_etapa1.md` §7.4) y en 6 pasos baja a ≈ 3.57, **por debajo del azar**. El ajuste empieza a
  discriminar entre imágenes.

### Norma del gradiente (revisión de `max_grad_norm`, P5′)

Mediana y máximo de `grad_norm` (antes del recorte) en los 6 pasos:

| Modelo | NF4 (mediana / máx.) | bf16 (mediana / máx.) |
|---|---|---|
| LLaVA-OV-0.5B | 1.62 / 4.43 | 1.63 / 4.04 |
| InternVL3-1B | 3.09 / 8.89 | 2.86 / 9.69 |
| Qwen3.5-0.8B-Base | 2.86 / 5.96 | 2.61 / 5.61 |
| VL-JEPA | 4.97 / 9.10 | 4.93 / 8.47 |

Con `max_grad_norm` 0.3, el recorte actúa en todos los pasos de los 4 modelos. **Se mantiene 0.3**
(decisión del usuario, 20-11-2026). Con Adam, recortar siempre no reduce el tamaño del paso, porque el
optimizador divide por la escala del gradiente: lo que hace es normalizar la norma de cada paso. Es el mismo
régimen de QLoRA [8]. Con 1.0 el recorte también actuaría casi siempre, porque todas las medianas superan 1.
Son normas de los primeros 6 pasos, que suelen ser las más altas.

## 2. Grilla de hiperparámetros de los VLM (paso B4a, job `s2_grid_vlm`, 20/21-11-2026)

36 corridas NF4 (3 modelos × LR {1e-4, 2e-4, 5e-4} × r {16, 64} × conector {×1, ×5}), 150 pasos con lote 64,
evaluación en las 500 imágenes de val en los pasos 0, 50, 100 y 150 (`configs/train/grid.yaml`). Las 36 terminaron
(`status: completed`). Tabla completa: `runs/_tablas/s2_grid.csv` (`scripts/summarize_train.py --table s2_grid`).
Análisis: notebook 03 §2–3.

`attr_mean` en el paso 150 (regla de la grilla; G2):

| LR · r · conector | InternVL3-1B | LLaVA-OV-0.5B | Qwen3.5-0.8B-Base |
|---|---|---|---|
| 1e-4 · 16 · ×1 | 0.7925 | 0.7825 | **0.7930** |
| 1e-4 · 16 · ×5 | **0.7995** | 0.7890 | 0.7920 |
| 1e-4 · 64 · ×1 | 0.7885 | 0.7825 | 0.7915 |
| 1e-4 · 64 · ×5 | 0.7975 | 0.7910 | 0.7930 |
| 2e-4 · 16 · ×1 | 0.7855 | 0.7795 | 0.7910 |
| 2e-4 · 16 · ×5 | 0.7920 | 0.7915 | 0.7860 |
| 2e-4 · 64 · ×1 | 0.7875 | 0.7830 | 0.7890 |
| 2e-4 · 64 · ×5 | 0.7950 | **0.7935** | 0.7825 |
| 5e-4 · 16 · ×1 | 0.7945 | 0.7880 | 0.7850 |
| 5e-4 · 16 · ×5 | 0.7935 | 0.7845 | 0.7785 |
| 5e-4 · 64 · ×1 | 0.7945 | 0.7895 | 0.7855 |
| 5e-4 · 64 · ×5 | 0.7905 | 0.7885 | 0.7765 |
| paso 0 (zero-shot, p1_attributes) | 0.284 | 0.303 | 0.429 |

**Ganadores** (anotados en `configs/train/models/<modelo>.yaml`):

| Modelo | LR | r | Conector | `attr_mean` (paso 150) | Segunda combinación |
|---|---|---|---|---|---|
| InternVL3-1B | 1e-4 | 16 | ×5 | 0.7995 | 1e-4 · 64 · ×5, 0.7975 |
| LLaVA-OV-0.5B | 2e-4 | 64 | ×5 | 0.7935 | 2e-4 · 16 · ×5, 0.7915 |
| Qwen3.5-0.8B-Base | 1e-4 | 16 | ×1 | 0.7930 | 1e-4 · 64 · ×5, 0.7930 (**empate**; G4) |

Lectura (lo medido y lo que es estimación):

- **Las diferencias entre combinaciones son pequeñas.** Dentro de cada modelo, el rango de las 12 va de 0.014
  (InternVL3, LLaVA-OV) a 0.017 (Qwen3.5), y el ganador supera a la segunda por 0.000–0.002. Como referencia
  (estimación, no medida): con 500 imágenes y p ≈ 0.8, el error estándar binomial de la exactitud de un atributo es
  ≈ 0.018. La comparación entre combinaciones es pareada (mismas imágenes), lo que reduce ese error, pero el
  ganador **no se distingue con seguridad** de varias alternativas. La robustez se cuantifica con el bootstrap
  pareado del notebook 03 §3 (`val_predictions` de cada corrida). Para el ajuste completo esto es poco grave:
  cualquier combinación cercana al máximo daría resultados equivalentes.
- **Qwen3.5:** empate exacto en 0.7930; se resolvió con la regla G4 (parsimonia), decidida por el usuario el
  22-11-2026, después de ver la tabla. Se declara así.
- **El ajuste satura pronto.** En 19 de las 36 corridas el mejor paso evaluado es el 50 (3 200 imágenes) y la pérdida de
  entrenamiento final es ≈ 0.19–0.23 en todas. De 0.28–0.43 (zero-shot) se pasa a ≈ 0.79 en los tres modelos,
  que quedan a ≤ 0.02 entre sí. La época completa (1 954 pasos) dirá si ese techo se mueve.
- **Tendencias débiles:** el conector ×5 gana en InternVL3 y LLaVA-OV, y en Qwen3.5 LR 5e-4 es lo peor. Con el
  ruido anterior son indicios, no conclusiones.
- **Limitación declarada (G2):** cada combinación se compara tras un schedule corto completo (LR recocido a 0 en
  150 pasos), no dentro de una época.

## 3. Grilla de VL-JEPA (paso B4b, job `s2_grid_vljepa`, 21/22-11-2026)

12 corridas NF4, mismo protocolo; métrica: InfoNCE en val (500 imágenes, lote 64; menor es mejor; azar ≈ ln 64 =
4.16). Las 12 terminaron; el paso 0 da 4.382 en todas. Tabla: `runs/_tablas/s2_grid_vljepa.csv`.

| LR · r | ×1 | ×5 |
|---|---|---|
| 1e-4 · 16 | 1.607 | 1.237 |
| 1e-4 · 64 | 1.615 | 1.240 |
| 2e-4 · 16 | 1.030 | 0.927 |
| 2e-4 · 64 | 1.011 | 0.891 |
| 5e-4 · 16 | 0.641 | 0.853 |
| 5e-4 · 64 | **0.633** | 0.781 |

**Ganador:** lr 5e-4 · r64 · ×1 (`configs/train/models/vljepa.yaml`). Lectura:

- **A diferencia de los VLM, aquí la grilla separa con claridad**: la InfoNCE va de 1.6 a 0.63, y el mejor paso es
  el 150 en las 12 corridas (no hay meseta en 150 pasos).
- **El LR domina.** El rango casi no importa (r16 frente a r64: ≤ 0.07). El multiplicador del conector interactúa
  con el LR: ×5 ayuda con LR 1e-4 y 2e-4 y empeora con 5e-4. Lectura posible (no comprobada): el conector
  rinde mejor con un LR efectivo de ≈ 5e-4–1e-3, que se alcanza con 1e-4 · ×5 o con 5e-4 · ×1, y 2.5e-3 (5e-4 · ×5)
  ya es demasiado.
- **El ganador está en el borde del eje de LR** (G5): podría haber un óptimo por encima de 5e-4, o la grilla corta
  podría favorecer el LR alto porque avanza más en 150 pasos. Se acepta y se declara (usuario, 22-11-2026).
- La InfoNCE de val mide discriminación en el espacio de embeddings, no la exactitud por atributo: el número
  comparable con los VLM sale de B7, con el Y-Decoder de la etapa 2.

## 4. Ajuste completo de los VLM (paso B5, job `s2_train_vlm`, 21/22-11-2026)

1 época (1 954 pasos, lote 64) con el ganador de cada modelo; NF4 y control bf16. Las 6 terminaron
(`runs/_tablas/s2_train.csv`). `attr_mean` en las 500 imágenes de val (P1):

| Modelo | Precisión | Paso 0 | Paso 1 954 | Mejor paso | Mejor valor | Pico (GB) |
|---|---|---|---|---|---|---|
| InternVL3-1B | NF4 | 0.284 | 0.8115 | 400 | 0.8175 | 14.35 |
| InternVL3-1B | bf16 | 0.229 | 0.8245 | 1 954 | 0.8245 | 12.27 |
| LLaVA-OV-0.5B | NF4 | 0.303 | 0.8180 | 1 400 | 0.8245 | 13.08 |
| LLaVA-OV-0.5B | bf16 | 0.275 | 0.8155 | 400 | 0.8305 | 12.15 |
| Qwen3.5-0.8B-Base | NF4 | 0.429 | 0.8200 | 1 954 | 0.8200 | 4.24 |
| Qwen3.5-0.8B-Base | bf16 | 0.455 | 0.8270 | 400 | 0.8270 | 5.03 |

- **La época completa sube ≈ 0.02–0.03 sobre la grilla** (≈ 0.79–0.80 en 150 pasos), y los tres modelos quedan
  entre 0.82 y 0.83. La curva se aplana pronto: en 3 de 6 el mejor paso es el 400 (≈ 20 % de la época).
- **El "mejor valor" es optimista**: es el máximo de 11 evaluaciones sobre las mismas 500 imágenes con que se
  elige. El número que se reporta en val es el de las 10 000 (B7, P1).
- **bf16 frente a NF4:** en el mejor valor, bf16 queda 0.006–0.007 arriba en los tres. Es del orden del ruido de 500
  imágenes; B7 (10 000) dirá si hay una diferencia real.
- **El paso 0 difiere entre NF4 y bf16** (p. ej. InternVL3 0.284 frente a 0.229): es el zero-shot de cada precisión
  sobre 500 imágenes, coherente con el control bf16 de la etapa 1.

## 5. Ajuste completo de VL-JEPA (paso B5, job `s2_cadena`, 23-11-2026)

1 época (1 954 pasos, lote 64) con el ganador de la grilla (lr 5e-4 · r64 · ×1). Métrica de selección: InfoNCE
bidireccional en las 500 imágenes de val (P7; azar ≈ ln 64 = 4.16). `runs/_tablas/s2_train_vj.csv`.

| Precisión | Pérdida train (primera → última) | InfoNCE val, paso 0 | InfoNCE val, paso 1 954 (= mejor) | Pico (GB) | Duración |
|---|---|---|---|---|---|
| NF4 | 4.133 → 0.177 | 4.382 | **0.2334** | 15.73 | 8 666 s |
| bf16 | 4.062 → 0.179 | 4.306 | **0.2347** | 21.09 | 8 948 s |

- **El ajuste lleva a VL-JEPA de no discriminar (InfoNCE sobre el azar) a discriminar con claridad** entre las 64
  imágenes de cada lote. La grilla, con 150 pasos, había llegado a 0.63.
- **El mejor paso es el último en ambas precisiones**: a diferencia de los VLM, no hay meseta dentro de la época.
  Más pasos probablemente seguirían bajando la InfoNCE; el presupuesto es el mismo para los cuatro (1 época).
- **Control bf16 (P10′, solo en embeddings): NF4 y bf16 quedan prácticamente iguales** (0.2334 frente a 0.2347).
  Tras el ajuste, la desventaja de NF4 que dejaba el Y-Encoder cuantizado en zero-shot (coseno 0.876 contra bf16,
  `resultados_etapa1.md` §7.4) no se ve en la InfoNCE. Es una comparación sobre 500 imágenes y una sola semilla.
- La InfoNCE mide discriminación en el espacio de embeddings, no exactitud por atributo: la cifra comparable con los
  VLM sale de B7 (val completo con el Y-Decoder de la etapa 2).

Y-Decoder de la etapa 2 (B6, job `s2_cadena`, 2 988 s): 20 épocas sobre el Y-Encoder ajustado, partiendo del genérico
(`runs/ydec_vljepa_open_msrvtt_nf4_ft_nf4_k8_r64_e20_cont`). Techo en val (decodificar el `S_Y` del caption
verdadero, 500 imágenes), paso elegido y últimas evaluaciones:

| Paso | forma | x | y | color | attr_mean | caption exacto |
|---|---|---|---|---|---|---|
| **10 800 (elegido, `decoder_best`)** | 1.000 | 1.000 | 1.000 | 0.992 | **0.9980** | 0.822 |
| 13 600 | 1.000 | 1.000 | 1.000 | 0.950 | 0.9875 | 0.816 |
| 13 680 (último) | 1.000 | 1.000 | 1.000 | 0.966 | 0.9915 | 0.826 |

- **El lector deja de ser el cuello de botella**: el techo pasa de ≈ 0.12 con el genérico (`resultados_etapa1.md`
  §7c) a ≈ 0.99. Decodificado desde el `S_Y` del caption, recupera los cuatro atributos y el 82 % de los captions
  palabra por palabra.
- **Este techo no es alcanzable desde la imagen en el color**: `S_Y` codifica el caption, que incluye el nombre de
  la paleta; la predicción Ŝ_Y sale de la imagen, que no la muestra. El color de VL-JEPA en B7 queda acotado por el
  mismo techo de 0.410 que los VLM.
- **Paso elegido: 10 800** (máximo de `attr_mean` en val, `is_best` en `val_log.jsonl`; el run no escribe
  `best.json`). Después baja un poco (0.988–0.992): leve sobreajuste en las últimas épocas, sin efecto porque se
  usa `decoder_best`.

## 6. Val completo de los VLM ajustados (paso B7, job `s2_cadena`, 23-11-2026)

`adapter_best` de cada ajuste sobre las 10 000 imágenes de val, prompt `p1_attributes`, mismo `infer.py` y
`score.py` que la etapa 1 (P1). `runs/_tablas/etapa2_val.csv`. 0 respuestas cortadas; mediana de 20–22 tokens.

| Modelo | Precisión | forma | x | y | color | attr_mean | Bleu-4 | ROUGE-L | CIDEr | Zero-shot p1 (NF4) |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B-Base | NF4 | 0.999 | 1.000 | 0.999 | 0.266 | **0.8159** | 0.467 | 0.560 | 2.485 | 0.416 |
| | bf16 | 0.994 | 1.000 | 0.983 | 0.298 | 0.8186 | 0.420 | 0.543 | 2.716 | |
| InternVL3-1B | NF4 | 0.996 | 1.000 | 0.987 | 0.278 | **0.8152** | 0.421 | 0.543 | 2.718 | 0.274 |
| | bf16 | 1.000 | 1.000 | 1.000 | 0.249 | 0.8120 | 0.468 | 0.560 | 2.442 | |
| LLaVA-OV-0.5B | NF4 | 1.000 | 1.000 | 1.000 | 0.259 | **0.8147** | 0.461 | 0.557 | 2.462 | 0.306 |
| | bf16 | 1.000 | 1.000 | 0.995 | 0.310 | 0.8259 | 0.410 | 0.560 | 2.479 | |

Lectura (lo medido; pruebas pareadas en §9):

- **Forma y posición quedan resueltas** (≥ 0.983 en las seis condiciones; ≥ 0.987 en NF4). **Todo el error que
  queda es de color** (0.25–0.31).
- **El color está acotado por el dataset.** El nombre depende de una paleta elegida al azar que la imagen no
  muestra; el mejor lector posible acierta 0.410 (techo del color, `resultados_etapa1.md` §2). Con forma y posición
  perfectas, el techo de `attr_mean` es (1 + 1 + 1 + 0.410) / 4 ≈ 0.853. Los VLM ajustados quedan a 0.03–0.04 de ese
  techo. Los `peek` muestran el mecanismo: aciertan el matiz y eligen un nombre de una paleta frecuente (sobre todo
  `tab:`: cyan, olive, red), que coincide con la referencia solo cuando el caption usó esa misma paleta.
- **Los tres VLM quedan empatados en NF4** (0.8147–0.8159, a 0.0012 entre sí). El ajuste borra la diferencia del
  zero-shot (0.27–0.42): +0.40 a +0.54 de `attr_mean`.
- **El mejor valor en 500 imágenes era optimista** en 0.002–0.010 (NF4: 0.8175 / 0.8245 / 0.8200 en el ajuste,
  frente a 0.8152 / 0.8147 / 0.8159 aquí), como se esperaba de elegir el máximo de 11 evaluaciones.
- **bf16 frente a NF4** (attr_mean): LLaVA-OV +0.011, Qwen3.5 +0.003, InternVL3 −0.003. Las diferencias están en el
  color (LLaVA-OV 0.310 frente a 0.259); la de LLaVA-OV es significativa (IC95 [+0.008, +0.014]); las de Qwen3.5 e
  InternVL3 quedan en el borde (§9).
- **Las métricas de texto no ordenan igual que la fidelidad**: InternVL3 NF4 tiene el CIDEr más alto (2.718) con la
  misma `attr_mean` que LLaVA-OV NF4 (2.462). Dependen de cuál de las 5 plantillas de M3DI imita cada modelo
  (InternVL3 usa casi siempre "At the … of the picture is a …"), no de si la descripción es correcta.

## 7. VL-JEPA ajustado en val completo (paso B7, job `s2_val_vj`, 23-11-2026)

`adapter_best` de VL-JEPA NF4 (InfoNCE) + Y-Decoder de la etapa 2 (`decoder_best`, paso 10 800), 10 000 imágenes,
`p1_attributes` (795 s). Misma puntuación que los VLM (`runs/_tablas/etapa2_val.csv`).

| Modelo (NF4) | forma | x | y | color | attr_mean | Bleu-4 | ROUGE-L | CIDEr | Zero-shot |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B-Base | 0.999 | 1.000 | 0.999 | 0.266 | 0.8159 | 0.467 | 0.560 | 2.485 | 0.416 |
| InternVL3-1B | 0.996 | 1.000 | 0.987 | 0.278 | 0.8152 | 0.421 | 0.543 | 2.718 | 0.274 |
| LLaVA-OV-0.5B | 1.000 | 1.000 | 1.000 | 0.259 | 0.8147 | 0.461 | 0.557 | 2.462 | 0.306 |
| **VL-JEPA** | 0.999 | 0.997 | 1.000 | **0.234** | **0.8073** | 0.436 | 0.554 | 2.345 | 0.0039 |

- **El ajuste cambia la conclusión de la etapa 1.** VL-JEPA pasa de 0.004 (zero-shot, lector genérico) a **0.807**,
  a 0.007–0.009 de los VLM. Forma y posición quedan resueltas igual que en los VLM (≥ 0.997).
- **La diferencia con los VLM está casi toda en el color** (0.234 frente a 0.259–0.278), más 0.003 en x. Con
  prueba pareada: VL-JEPA queda bajo cada VLM con IC 95 % que excluye el 0 (§9).
- **Por qué el color:** el `peek` muestra que VL-JEPA reparte el nombre entre muchas paletas (`xkcd:`, CSS:
  `deeppink`, `lawngreen`, `azure`), mientras los VLM se concentran en nombres `tab:` frecuentes. Acierta el
  matiz y elige un nombre plausible, pero de una paleta que la imagen no permite deducir. Lectura sobre 8 ejemplos;
  la distribución completa, en el notebook 03 §6.
- La comparación es la del protocolo, pero con diferencias declaradas: VL-JEPA se elige por InfoNCE (P7) y su
  texto lo escribe un decodificador propio (§2.4), no el modelo.
- `peek` reporta `tokens: mediana=0` en VL-JEPA porque su inferencia no registra el conteo de tokens generados
  (el texto lo produce el Y-Decoder): no indica respuestas vacías (0 omisiones en los 4 atributos).

## 8. Pérdida de información por etapa, VL-JEPA ajustado (paso B8, job `infoloss_ft`, 23-11-2026)

Sondas por factor (`scripts/info_loss.py`, `docs/metodologia.md` §2.5) sobre el modelo ajustado con su Y-Decoder:
E1 X-Encoder, E2 Predictor, E3 Ŝ_Y, E4 texto decodificado desde Ŝ_Y; T1 S_Y del caption, T2 texto decodificado
desde S_Y. Información en bits (recortada a [0, H]). `runs/infoloss_vljepa_open_msrvtt_nf4_p1_attributes_ft/tabla_discretos.csv`.

| Factor | H (bits) | E1 | E2 | E3 | E4 | T1 | T2 |
|---|---|---|---|---|---|---|---|
| forma (exactitud) | 2.81 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| x | 1.58 | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 | 1.000 |
| y | 1.58 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| color (exactitud) | 5.69 | 0.313 | 0.383 | 0.375 | 0.222 | 0.989 | 0.991 |
| color (información, bits) | 5.69 | 2.27 | 3.23 | 3.21 | 3.35 | 5.62 | 5.65 |

- **Forma y posición no pierden información en ninguna etapa** (≥ 0.998 de exactitud de sonda desde E1).
- **El color es el único factor con pérdida, y está antes del texto:**
  - Del lado de la imagen hay 2.3–3.4 bits de los 5.7 del nombre del color; del lado del caption (T1, T2), ≈ 5.6.
    La **brecha T1 − E3 = 2.41 bits** se interpreta como la paleta, que está en el caption y no en la imagen (es el
    mismo límite que el techo del color, 0.410, en los VLM; interpretación, no medición separada).
  - **El Predictor agrega información** respecto del X-Encoder congelado (E1 → E3: +0.94 bits; exactitud de sonda
    0.31 → 0.37–0.38, cerca del techo de 0.41).
  - **El Y-Decoder no pierde bits pero sí exactitud:** E3 → E4 da +0.14 bits y la exactitud baja de 0.375 (sonda
    sobre Ŝ_Y) a 0.222 (texto). Leído junto con el `peek`: el texto conserva el matiz (información) pero no elige el
    nombre exacto que una sonda lineal elegiría. T1 → T2 ≈ 0: el decodificador es casi sin pérdida sobre S_Y.
- **Sin contraparte de la etapa 1** (cancelada en CE1): no se puede medir cuánto de esto cambió el ajuste. El comando
  sigue en `configs/queues/stage1_infoloss.txt` (solo inferencia).
- Diferencias negativas pequeñas (p. ej. −0.03 bits en T1 → T2) son ruido de estimación.

## 9. Pruebas pareadas en val (notebook 03, ejecutado en el cluster el 24-11-2026)

Sobre las mismas 10 000 imágenes de val: McNemar con corrección de continuidad por atributo y bootstrap del IC95 de
la diferencia de `attr_mean`. Tablas: `reports/tables/etapa2/zeroshot_vs_ajustado.csv` y `control_bf16.csv`.

**Zero-shot → ajustado (NF4, `p1_attributes`).** Todas las mejoras son significativas:

| Modelo | zero-shot | ajustado | Δ attr_mean [IC95] | Δ color | p McNemar (color) |
|---|---|---|---|---|---|
| Qwen3.5 | 0.416 | 0.816 | +0.400 [+0.395, +0.404] | +0.142 | 1e-146 |
| InternVL3 | 0.274 | 0.815 | +0.541 [+0.536, +0.546] | +0.061 | 5e-29 |
| LLaVA-OV | 0.306 | 0.815 | +0.509 [+0.504, +0.513] | +0.049 | 4e-19 |
| VL-JEPA | 0.003 | 0.807 | +0.804 [+0.802, +0.806] | +0.224 | < 1e-300 |

En forma, x e y casi no hay imágenes que el zero-shot acierte y el ajustado falle (c ≤ 36 de 10 000). En color sí
las hay en los VLM (801–1 239), aunque el ajuste gana en neto. El zero-shot de VL-JEPA aquí es con `p1_attributes`
(0.003), no el prompt elegido en la etapa 1 (`p4m`, 0.004).

**NF4 frente a bf16** (nf4 − bf16, attr_mean):

| Modelo | Condición | Δ [IC95] | Lectura |
|---|---|---|---|
| LLaVA-OV | ajustado | −0.011 [−0.014, −0.008] | NF4 peor; significativo en y y color |
| Qwen3.5 | ajustado | −0.003 [−0.005, +0.000] | en el borde |
| InternVL3 | ajustado | +0.003 [+0.000, +0.006] | en el borde; y y color significativos en sentidos que se compensan |
| Qwen3.5 | zero-shot | −0.027 [−0.031, −0.022] | NF4 peor |
| InternVL3 | zero-shot | +0.056 [+0.052, +0.061] | NF4 mejor (bf16 omite la posición, `resultados_etapa1.md` §4b) |

**Entre modelos ajustados (NF4, notebook 03 §7b, 24-11-2026).** 6 pares sobre las mismas 10 000 imágenes; McNemar con
Bonferroni (p < 0.0083). Tabla: `reports/tables/etapa2/entre_modelos_ajustados.csv`.

| A − B | Δ attr_mean [IC95] | Δ forma | Δ x | Δ y | Δ color |
|---|---|---|---|---|---|
| LLaVA-OV − InternVL3 | −0.0005 [−0.0034, +0.0024] | +0.004* | 0 | +0.013* | −0.019* |
| LLaVA-OV − Qwen3.5 | −0.0012 [−0.0038, +0.0016] | +0.001* | 0 | +0.001* | −0.007 |
| InternVL3 − Qwen3.5 | −0.0007 [−0.0035, +0.0021] | −0.003* | 0 | −0.012* | +0.012 (p = 0.038) |
| LLaVA-OV − VL-JEPA | **+0.0074 [+0.0045, +0.0103]** | +0.001* | +0.003* | 0.000 | **+0.025*** |
| InternVL3 − VL-JEPA | **+0.0079 [+0.0046, +0.0110]** | −0.003* | +0.003* | −0.013* | **+0.044*** |
| Qwen3.5 − VL-JEPA | **+0.0086 [+0.0054, +0.0116]** | 0.000 | +0.003* | −0.001 | **+0.032*** |

\* significativo con Bonferroni.

- **Los tres VLM ajustados no se distinguen en `attr_mean`** (los tres IC incluyen el 0). Sí difieren por atributo, en
  sentidos que se compensan: InternVL3 falla más en y (−0.012/−0.013) y en forma, y acierta más en color que LLaVA-OV
  (+0.019).
- **VL-JEPA queda bajo cada VLM, con IC que excluye el 0** (−0.007 a −0.009). La diferencia es casi toda de color
  (+0.025 a +0.044 a favor de los VLM; su aporte a `attr_mean`, Δcolor/4 = 0.006–0.011, cubre la mayor parte o toda la brecha), más un 0.003 en x, significativo frente
  a los tres. En y, VL-JEPA supera a InternVL3 (+0.013).
- Esto confirma con prueba pareada la lectura de las §6–7 y la aproximación no pareada de test (`resultados_test.md`
  §3). En test no hay prueba pareada (decisión pendiente).

## 10. Matrices de confusión, color en detalle y VL-JEPA por componente (notebook 03 §6b, §6c y §8c, 06-12-2026)

Ejecutado en el cluster con el commit `58c038a`. Figuras y tablas en `reports/{figures,tables}/etapa2/`. El análisis de
color es **descriptivo** (la métrica sigue siendo D1). Tolerancia de matiz: 28.2° (p95 en train).

> Detalle corregido después de ejecutar: en `confusion_resumen.csv`, la columna "confusión principal" muestra
> `clase → clase (0.0000)` cuando el modelo no comete errores en ese atributo. El código ya está corregido
> (`— (sin errores)`) y el CSV se arregla con la próxima ejecución. Las cifras no cambian.

### 10a. Confusiones de forma y posición tras el ajuste

Ajustados NF4: forma, x, y y posición 3 × 3 ≥ 0.987 en los cuatro modelos. Lo que queda es residual y concuerda con
§9. InternVL3 es el más bajo en y y en posición (0.987; `top → mid` 0.76 % del total) y en forma (`head`, 0.985).
VL-JEPA: posición 0.997, x 0.997.

### 10b. Color: ¿percepción o nombre?

| Run (NF4 salvo indicación) | correcto | matiz compatible | matiz incompatible | matiz bien | exactitud \| matiz bien | nombres (H bits) |
|---|---|---|---|---|---|---|
| LLaVA-OV ajustado | 0.259 | 0.709 | 0.033 | 0.968 | 0.268 | 72 (4.90) |
| LLaVA-OV ajustado bf16 | 0.310 | 0.633 | 0.057 | 0.943 | 0.328 | 33 (3.74) |
| InternVL3 ajustado | 0.278 | 0.631 | 0.092 | 0.909 | 0.306 | 32 (3.59) |
| InternVL3 ajustado bf16 | 0.249 | 0.717 | 0.035 | 0.965 | 0.257 | 74 (5.33) |
| Qwen3.5 ajustado | 0.266 | 0.706 | 0.028 | 0.972 | 0.274 | 75 (5.25) |
| Qwen3.5 ajustado bf16 | 0.298 | 0.606 | 0.096 | 0.904 | 0.330 | 33 (3.66) |
| **VL-JEPA ajustado** | 0.234 | 0.749 | **0.017** | **0.983** | 0.238 | 90 (5.92) |
| lector del techo | 0.410 | 0.575 | 0.015 | 0.985 | 0.417 | 66 (5.05) |

(No hay omisiones de color en los ajustados. Entropía de los nombres de referencia: 5.69 bits.)

- **Tras el ajuste, el error de color es casi todo de nombre, no de percepción.** El "matiz bien" pasa de 0.79–0.81
  (zero-shot, `p1`) a 0.91–0.98. El matiz incompatible queda en 1.7–9.6 %.
- **VL-JEPA es el que mejor percibe el matiz y el que peor lo nombra.** Su "matiz bien" (0.983) es prácticamente el del
  lector del techo (0.985). En la comparación pareada (`color_entre_modelos.csv`, IC95 por bootstrap) supera en
  "matiz bien" a los tres VLM (Δ = +0.011 a +0.074, IC excluye 0), mientras queda bajo ellos en exactitud
  (−0.025 a −0.044). **La brecha de VL-JEPA en `attr_mean` (§9) es entonces de elección de nombre, no de percepción.**
- InternVL3 frente a Qwen3.5: InternVL3 acierta más el nombre (+0.012 [+0.001, +0.023]) pero ve peor el matiz
  (−0.063 [−0.069, −0.057]).
- **Elección del nombre dado el matiz:** todos quedan bajo el lector del techo en `exactitud | matiz bien`
  (0.24–0.33 frente a 0.42). VL-JEPA usa 90 nombres con 5.92 bits de entropía, más que el lector del techo y algo más
  que la propia referencia.
  - *Interpretación, no medida:* VL-JEPA reproduce la variedad de nombres del dataset en vez de elegir el más probable
    para cada matiz, y eso baja la exactitud esperada.
- **NF4 frente a bf16 en color es sobre todo estrategia de nombre.** LLaVA-OV y Qwen3.5 en bf16 usan 33 nombres
  (H ≈ 3.7 bits) concentrados en `tab:`: exactitud con referencia `tab` 0.65, frente a 0.41 en NF4. Aciertan más
  nombres exactos aunque ven peor el matiz. En InternVL3 es al revés.
- **Por paleta** (`color_por_paleta.csv`): VL-JEPA es el mejor con referencia `css` (0.326) y el peor con `tab` (0.184).
  El lector del techo da tab 0.51 / css 0.45 / xkcd 0.27.
- Acuerdo de término básico: VL-JEPA ajustado 0.734, casi el del lector del techo (0.741); los VLM ajustados, 0.61–0.69.

### 10c. VL-JEPA por componente (§8c; 2 000 imágenes de val; `vljepa_componentes*`)

| Atributo | E1 | E2 | E3 | E4 | T1 | T2 | H (bits) |
|---|---|---|---|---|---|---|---|
| forma, x, y (exactitud) | ≥ 0.998 | 1.000 | 1.000 | ≥ 0.998 | 1.000 | 1.000 | 2.81 / 1.58 / 1.58 |
| color (exactitud) | 0.312 | 0.383 | 0.374 | 0.222 | 0.989 | 0.991 | 5.69 |
| color (información, bits) | 2.27 | 3.23 | 3.21 | 3.35 | 5.62 | 5.65 | 5.69 |
| matiz continuo (R²) | 0.984 | 0.997 | 0.996 | — | 0.993 | — | — |

- El **matiz** llega intacto hasta Ŝ_Y (R² 0.996 en E3). Los 2.41 bits de brecha entre T1 y E3 corresponden al nombre
  dentro de la paleta, que el caption contiene y la imagen no.
- **El texto decodificado (E4) tiene tanta información de color como E3 (3.35 frente a 3.21 bits, cotas inferiores) y
  menos exactitud (0.222 frente a 0.374).** El decodificador no pierde información de color, pero no elige el nombre
  más probable, lo que concuerda con la interpretación de 10b. Color del texto E4: matiz bien 0.979, matiz
  incompatible 0.022 (`vljepa_color_E4_T2.csv`). La exactitud 0.2220 calculada desde el texto coincide con `acc_E4`.
- Factores que el caption no contiene (`vljepa_componentes_continuos.csv`, R² E1 → E3):
  - Rotación del objeto: 0.51–0.63 → 0.18–0.28.
  - Color del foco: 0.87 → 0.80.
  - Posición del foco: 0.95 → 0.72.
  - Color de fondo: 0.99 → 0.95.

  En T1 los cuatro son ≈ 0. El ángulo es parcialmente legible desde el X-Encoder y el Predictor lo descarta (P2 del
  enunciado).

## 11. Variabilidad entre semillas (job `s2_seeds`, 06–08-12-2026; notebook 03 §7c, ejecutado el 08-12-2026)

Decisión del usuario (06-12-2026): repetir **solo el ajuste NF4** de los 4 modelos con **4 semillas nuevas (1–4)**, en
una GPU. Lo demás es idéntico al ajuste reportado (semilla 0): hiperparámetros ganadores, 1 época, lote 64,
`p1_attributes` y selección del checkpoint en las mismas 500 imágenes de val. La semilla cambia la inicialización de
LoRA, el orden de los datos y las máscaras de dropout. VL-JEPA entrena además su propio Y-Decoder en cada semilla.

- Colas: `configs/queues/stage2_seeds_{train,ydec,val}.txt`, encadenadas por `scripts/run_seeds.sh` (commit `17fb625`).
  Los 32 pasos terminaron con código 0; los 16 runs `seeds_s{1..4}_*_val` tienen las 10 000 predicciones.
- Tablas: `semillas_por_run`, `semillas_resumen`, `semillas_entre_modelos`; figura `semillas_variabilidad`.
- Alcance: descriptivo y solo en val. Test no se vuelve a usar.

**Por semilla (val completo, 10 000 imágenes):**

| Modelo | | s0 | s1 | s2 | s3 | s4 | media ± DE | mejor paso |
|---|---|---|---|---|---|---|---|---|
| LLaVA-OV | attr_mean | 0.8147 | 0.8327 | 0.8220 | **0.8366** | 0.8262 | 0.8264 ± 0.0087 | 400–1400 |
| | color | 0.259 | 0.332 | 0.295 | 0.365 | 0.308 | 0.312 ± 0.040 | |
| | color válido (§12) | 0.667 | 0.792 | 0.692 | 0.866 | 0.790 | 0.762 ± 0.081 | |
| InternVL3 | attr_mean | 0.8152 | 0.8204 | 0.8291 | **0.8359** | 0.8241 | 0.8249 ± 0.0080 | 400–1200 |
| | color | 0.278 | 0.283 | 0.321 | 0.362 | 0.298 | 0.308 ± 0.034 | |
| | color válido | 0.689 | 0.668 | 0.785 | 0.856 | 0.748 | 0.749 ± 0.076 | |
| Qwen3.5 | attr_mean | 0.8159 | 0.8302 | 0.8278 | **0.8376** | 0.8248 | 0.8273 ± 0.0079 | 800–1954 |
| | color | 0.266 | 0.326 | 0.321 | 0.358 | 0.310 | 0.316 ± 0.033 | |
| | color válido | 0.676 | 0.765 | 0.760 | 0.847 | 0.749 | 0.759 ± 0.061 | |
| VL-JEPA | attr_mean | 0.8073 | **0.8143** | 0.8101 | 0.8126 | 0.8096 | 0.8108 ± 0.0027 | 1800–1954 |
| | color | 0.234 | 0.261 | 0.242 | 0.251 | 0.242 | 0.246 ± 0.010 | |
| | color válido | 0.598 | 0.647 | 0.603 | 0.622 | 0.602 | 0.614 ± 0.020 | |

(DE con n − 1, 5 semillas. Forma, x e y quedan en 0.98–1.00 en las 20 corridas: toda la variación es de color.)

- **La variación entre semillas supera con creces a la de las imágenes.** El error estándar por muestreo de `attr_mean`
  es ≈ 0.0012; la DE entre semillas es 6.7–7.4 veces eso en los VLM y 2.5 veces en VL-JEPA. Los IC de §9 (un modelo
  fijo) subestiman cuánto cambia el resultado al repetir el ajuste.
- **Los VLM varían más que VL-JEPA** (DE 0.008–0.009 frente a 0.003). En los VLM, el paso elegido salta entre 400 y
  1954; en VL-JEPA, que elige por InfoNCE y sigue mejorando hasta el final, queda en 1800–1954.
- **Entre modelos** (`semillas_entre_modelos`, Welch sobre las medias de las 5 semillas; descriptivo):
  - **Los tres VLM no se distinguen** en ninguna métrica (|Δ| / EE ≤ 0.5 en `attr_mean`, color y color válido).
  - **VL-JEPA queda bajo cada VLM** en `attr_mean` (Δ = 0.014–0.016, |Δ| / EE = 3.8–4.4) y en color válido
    (Δ = 0.13–0.15), con **rangos de semillas separados**. En "matiz bien" queda **sobre** los tres (Δ = +0.035 a
    +0.064, rangos separados). Esto confirma con 5 semillas la lectura de §10b: VL-JEPA percibe mejor el matiz y elige
    peor el nombre.

**Hallazgo: la semilla 0 es la peor en los 4 modelos, y la 3 la mejor en los 3 VLM.**
- Bajo semillas intercambiables e independientes entre modelos, que la misma semilla quede última en los cuatro tiene
  probabilidad 5 · (1/5)⁴ = 0.008.
- Se descartó una diferencia de código o de configuración: los `config.yaml` de s0 y s1 son idénticos salvo la
  semilla, y entre el commit de los ajustes de la semilla 0 (`d75a2ab`; `5b6eb93` en VL-JEPA) y `17fb625` no cambió
  nada en `src/vlmfid/train`, `src/vlmfid/models` ni `src/vlmfid/data`. Mismas versiones de torch, transformers, peft
  y bitsandbytes.
- *Hipótesis, no medida:* la semilla fija la permutación de train (`epoch_permutation`), que es **la misma para los 4
  modelos**. Un orden de datos desfavorable afecta a todos a la vez, y por eso las semillas no son independientes
  entre modelos. Para confirmarlo habría que separar la semilla del orden de datos de la de la inicialización (no hecho).
- **Consecuencias:**
  - Las comparaciones entre modelos con la **misma** semilla siguen siendo justas (mismo orden de datos), y su
    conclusión no cambia.
  - Las cifras absolutas de la semilla 0 (§6, §9, test) quedan en el extremo bajo: ≈ 1 punto bajo la media en
    `attr_mean` y ≈ 5 en color. Para el informe conviene reportar **media ± DE de las 5 semillas** junto a la semilla 0.

## 12. Color según la regla del generador (notebook 03 §6d, ejecutado el 08-12-2026)

**La regla.** Del código del generador (repo `imantdaunhawer/Multimodal3DIdent`, `generate_latents.py`):
`HSV(h, 1, 1)` → paleta al azar por muestra (Tableau, CSS4 o XKCD de matplotlib) → el color de esa paleta más cercano
por distancia euclidiana en RGB. Cada imagen tiene así **tres nombres válidos**, uno por paleta. Implementación:
`vlmfid.eval.color` (sección *Regla del generador*), tests en `tests/test_color.py`.

- **Verificación:** la regla reproduce el **100 %** de los nombres de train (125 000) y de val (10 000), en las tres
  paletas (`color_regla_generador`). La regla H1–H3 del EDA (notebook 01) reproducía solo ≈ 27 % porque buscaba en las
  tres paletas juntas, sin condicionar en la paleta del caption.
- **Ruido del render** (`color_ruido_render`, 2 000 imágenes de val, segmentación por contraste con el fondo, **sin**
  usar el matiz verdadero): desvío mediano entre el matiz de los pixeles y el latente **20.4°**; p95 97° (cola de
  segmentaciones fallidas, no usable como umbral). El 11° del EDA estaba sesgado hacia abajo porque su máscara filtraba
  por el matiz verdadero.

**El ejemplo `tab:cyan` / `xkcd:bright sky blue` / `xkcd:neon blue`** (`color_ejemplo_ficha`, `color_ejemplo_pares`,
figura `color_ejemplo_tramos`):

| Nombre | hex | matiz | tramo del generador (en su paleta) | ancho |
|---|---|---|---|---|
| tab:cyan | #17becf | 185.5° | 145.0°–209.9° | 64.9° |
| xkcd:neon blue | #04d9ff | 189.1° | 184.5°–190.4° | 5.9° |
| xkcd:bright sky blue | #02ccfe | 191.9° | 190.4°–198.3° | 7.9° |

- Los dos nombres XKCD son **tramos contiguos dentro del tramo de `tab:cyan`**: para una imagen que en Tableau se llama
  `tab:cyan`, la respuesta XKCD correcta es `neon blue` o `bright sky blue` según su matiz exacto.
- Entre los tres hay 2.8°–6.4° de matiz (ΔE2000 entre los RGB de los nombres: 4.8–10.3). Es menos que el ruido del
  render: **la imagen no permite distinguirlos**. Confundirlos no es un error de percepción.
- En los runs (`color_ejemplo_en_runs`): con referencia `tab:cyan`, los ajustados dicen sobre todo `cyan` (exacto) o
  nombres XKCD vecinos (bright teal, bright sky blue, bright aqua) con error mediano de 4°–8°. El lector del techo dice
  "bright sky blue" para imágenes `tab:cyan`, y eso es correcto en la paleta XKCD.

**Reclasificación de las respuestas** (`color_generador`; umbral de "vecino" = 20.4°, la mediana del ruido):

| Run (NF4 salvo indicación) | exacto | otra paleta | **color válido** | vecino | error | error: matiz mediana |
|---|---|---|---|---|---|---|
| LLaVA-OV zero-shot | 0.210 | 0.297 | 0.507 | 0.200 | 0.289 | 35° |
| LLaVA-OV ajustado | 0.259 | 0.409 | **0.667** | 0.284 | 0.049 | 27° |
| LLaVA-OV ajustado bf16 | 0.310 | 0.424 | 0.734 | 0.185 | 0.081 | 29° |
| InternVL3 zero-shot | 0.217 | 0.310 | 0.526 | 0.189 | 0.254 | 33° |
| InternVL3 ajustado | 0.278 | 0.411 | **0.689** | 0.192 | 0.120 | 32° |
| InternVL3 ajustado bf16 | 0.249 | 0.390 | 0.639 | 0.312 | 0.049 | 27° |
| Qwen3.5 zero-shot | 0.124 | 0.184 | 0.308 | 0.384 | 0.308 | 30° |
| Qwen3.5 ajustado | 0.266 | 0.410 | **0.676** | 0.283 | 0.041 | 27° |
| Qwen3.5 ajustado bf16 | 0.298 | 0.417 | 0.716 | 0.160 | 0.125 | 32° |
| VL-JEPA zero-shot | 0.010 | 0.020 | 0.030 | 0.041 | 0.287 | 94° (0.642 omitido) |
| VL-JEPA ajustado | 0.234 | 0.364 | **0.598** | 0.377 | **0.026** | 40° |
| lector del techo | 0.410 | 0.589 | 0.999 | 0.001 | 0.000 | — |

- **"Color válido" tiene techo 1 desde el matiz** (el lector del techo llega a 0.999), a diferencia del 0.410 de la
  exactitud por nombre. Es una métrica **descriptiva**: la del protocolo (D1) y la selección de checkpoints no cambian.
- **Tras el ajuste, los errores reales de color son pocos: 2.6–12 %** de las imágenes. Del resto de lo que el protocolo
  cuenta como fallo, 36–41 % es otra paleta (correcto) y 19–38 % es un vecino dentro del ruido del render.
- **VL-JEPA tiene el menor "color válido" y el menor error.** Usa nombres XKCD finos que caen al lado del correcto
  (vecino 0.377, el mayor). Concuerda con §10b.
- **Cautela sobre "vecino":** 20° abarca varios tramos XKCD (de 6°–8° en el ejemplo), así que la categoría es
  permisiva. Con el p95 del ruido (97°) casi todo sería vecino (`color_generador_umbral`); esa variante no se usa.
- **Comparación pareada** (`color_generador_entre_modelos`, semilla 0, IC95 por bootstrap): en color válido,
  InternVL3 > Qwen3.5 (+0.013) y LLaVA-OV < InternVL3 (−0.021) con IC que excluye 0, y los tres VLM superan a VL-JEPA
  (+0.070 a +0.091). Con 5 semillas (§11), solo la separación VLM–VL-JEPA se sostiene: la DE entre semillas de color
  válido en los VLM (0.06–0.08) es mayor que las diferencias entre ellos.
