# Datos clínicos (Instituto de Neurocirugía): cómo entran al framework

**Estado:** el framework está preparado y los datos todavía no llegan. Se supone que se parecen a M3DI: una
imagen por muestra, un caption de referencia y, quizás, atributos categóricos por imagen. Todo lo que
depende del formato real está marcado **PENDIENTE** en `configs/datasets/neuro.yaml` y en la §4.

## 1. Qué cambió en el código

El lado de los modelos (describers, QLoRA, InfoNCE de VL-JEPA, Y-Decoder, inferencia) ya era genérico:
trabaja con registros `{id, image_path, caption, ...}` de `load_manifest`. Lo único acoplado a M3DI era
**cómo se leen los datos** y **cómo se puntúa el texto**. Ambas cosas ahora las declara cada dataset en
`configs/datasets/<nombre>.yaml`, y se eligen con `data.dataset=<nombre>`.

| Pieza | Módulo | M3DI | Otro dataset |
|---|---|---|---|
| Raíz de los datos | `vlmfid.data.datasets` | `M3DI_ROOT` (igual que antes) | `root_env` / `default_root` del YAML |
| Manifiesto | `scripts/build_manifest.py` | layout de `vlmfid.data.m3di` | `layout: table` (`vlmfid.data.table`) |
| Prompts | `vlmfid.config._load_prompt` | `configs/prompts.yaml` | catálogo propio (`prompts:` del YAML) |
| Exactitud por atributo | `vlmfid.eval.scorers` | `vlmfid.eval.attributes` sin cambios | `lexicon` (léxico declarado) o `none` |
| Selección de checkpoint (VLM) | `train/config.py`, `train/evaluate.py` | `attr_mean` | `attr_mean` del léxico, o `selection_fallback` |
| Y-Decoder | `train/ydecoder.py` | `text_source=m3di` | `text_source=dataset` |
| Nombres de runs | `run_prefix` | sin cambios | prefijo `<dataset>_` (p. ej. `neuro_zeroshot_...`) |

M3DI conserva sus rutas, extractor, prompts y nombres de runs. Los runs existentes y los notebooks no se
ven afectados: los runs de otro dataset llevan prefijo y no entran en los glob de los notebooks.

## 2. Formato de entrada supuesto (`layout: table`)

Una tabla (CSV, JSONL o Parquet) con una fila por imagen. Puede venir en un archivo por split
(`{split}.csv`) o en uno solo con una columna de split. Las columnas son:

| Columna | Obligatoria | Uso |
|---|---|---|
| ruta de imagen, relativa a `NEURO_ROOT` | sí | imagen que reciben los modelos |
| caption / informe | sí | referencia de las métricas de texto y objetivo del ajuste |
| split | si hay un solo archivo | train / val / test |
| atributos | con `scorer: lexicon` | verdad de la exactitud por atributo |
| paciente o estudio (`group`) | recomendada | verificar que no haya fuga entre splits |
| id de imagen | no | si falta, se usa el nombre del archivo |

Al manifiesto **solo pasan las columnas declaradas**. Cualquier otra (RUT, nombre, fecha) se descarta y no
llega a `runs/` ni a `predictions.jsonl`. Antes de escribir nada, `build_manifest.py` se detiene si una imagen
o un grupo aparece en más de un split.

## 3. Protecciones

- **Privacidad:** `data/raw/`, `runs/` y los manifiestos que no son de M3DI (`data/manifests/*`, salvo
  `m3di_*`) están en `.gitignore`. Los datos clínicos y sus predicciones no salen del cluster.
- **Imágenes de más de 8 bits** (PNG o TIFF de 16 bits): `ImageRecordDataset` las rechaza con un error.
  `convert("RGB")` las recortaría en silencio. Las de 8 bits en escala de grises (`L`) se replican a 3 canales.
- **DICOM no se lee.** Si llega en DICOM, se exporta antes a PNG de 8 bits; esa conversión es parte de la
  decisión D3 (§4).
- **Sin atributos no hay ajuste de VLM:** con `scorer: none` y sin `selection_fallback`, `compose_train` se
  niega a correr. El protocolo elige el checkpoint por exactitud por atributo (CLAUDE.md §3), y cambiar ese
  criterio es una decisión, no un valor por defecto.
- **Test:** sigue bloqueado igual que en M3DI (solo `scripts/final_test.py`).

## 4. Decisiones pendientes (al recibir los datos)

| # | Decisión | Dónde se fija |
|---|---|---|
| D1 | Columnas reales y si hay splits oficiales; si no los hay, cómo se parte (por paciente, proporciones, semilla) | `neuro.yaml` → `table` |
| D2 | Qué atributos se evalúan, sus valores y las expresiones que los nombran (idioma de los informes) | `neuro.yaml` → `attributes`, `scorer: lexicon` |
| D3 | Preprocesamiento de imagen: ventana de intensidad o normalización a 8 bits, cortes de un volumen, resolución | conversión previa a PNG (no está implementada) |
| D4 | Prompts del dataset, equivalentes a `p1_attributes` de M3DI y en el idioma de los informes | `configs/prompts_neuro.yaml` |
| D5 | Si no hay atributos: criterio de selección de checkpoint de los VLM (p. ej. `val_loss`) | `neuro.yaml` → `selection_fallback` |
| D6 | Presupuesto de ajuste: 1 época puede ser poco o mucho según el tamaño del dataset; `val_limit`, `eval_every` | `configs/train/budget.yaml` (override por línea) |
| D7 | Y-Decoder: partir del genérico de MSR-VTT (`init_from`) o entrenar desde cero; épocas | cola del Y-Decoder |
| D8 | Revisión a mano del extractor por léxico sobre ejemplos reales, sobre todo las negaciones | antes de reportar números |

El extractor por léxico toma la **primera mención** de cada atributo, como en M3DI. A igual inicio, gana la
expresión más larga, así que "sin hemorragia" le gana a "hemorragia". Una negación separada del término
("no se observa ... hemorragia") **no** se resuelve: hay que medirla con ejemplos reales (D8) antes de
fiarse de los números.

## 5. Recorrido, una vez completado `neuro.yaml`

```bash
export NEURO_ROOT=/ruta/a/los/datos                       # en el cluster
uv run --no-sync python scripts/build_manifest.py --dataset neuro

# etapa 1: zero-shot (mismos modelos y cuantización que en M3DI)
uv run --no-sync python scripts/infer.py model=llava_ov data.dataset=neuro prompt=p0_minimal
uv run --no-sync python scripts/score.py runs/neuro_zeroshot_*_val --table neuro_etapa1

# etapa 2 (requiere D2 o D5)
uv run --no-sync python scripts/train.py model=llava_ov data.dataset=neuro prompt=<prompt de D4>

# VL-JEPA: Y-Decoder sobre los captions clínicos
uv run --no-sync python scripts/train_ydecoder.py model=vljepa data.dataset=neuro decoder.text_source=dataset \
    decoder.init_from=runs/ydec_vljepa_open_msrvtt_nf4_zs_nf4_msrvtt_k8_r64_e3/decoder_best
```

Los tests de esta capa (`tests/test_datasets.py`) usan datos sintéticos y corren en el cluster con el resto:
`uv run --no-sync pytest tests/test_datasets.py`.

## 6. Lo que no cubre

- **Análisis específicos de M3DI:** techo del color, desglose de color, pérdida de información por etapa
  (factores continuos de M3DI), `--baselines` de `score.py` y los notebooks 02 y 03. Para los datos clínicos
  harán falta análisis propios una vez conocidos los atributos.
- **Volúmenes 3D o varias imágenes por informe:** se supone una imagen por fila. Si un informe describe un
  estudio completo, hay que decidir qué imagen o imágenes recibe cada modelo; eso cambia el protocolo, no
  solo la lectura.
