"""Registro de datasets: qué datos usa un run y cómo se leen (configs/datasets/<nombre>.yaml).

El resto del framework (modelos, ajuste, inferencia) trabaja con registros genéricos de `load_manifest`
(imagen + caption + atributos). Lo que cambia de un dataset a otro se declara en su YAML:

    name          igual al nombre del archivo; es el `data.dataset` de la configuración
    root_env      variable de entorno con la raíz de los datos crudos (si no está, `default_root`)
    default_root  raíz por defecto, relativa al repo (data/raw/<nombre>)
    layout        m3di   layout crudo de Multimodal3DIdent (vlmfid.data.m3di)
                  table  una tabla (CSV, JSONL o Parquet) con ruta de imagen, caption y atributos
                         (vlmfid.data.table)
    table         solo con layout=table: archivo(s) y nombres de columnas
    prompts       catálogo de prompts del dataset (los de M3DI mencionan objetos 3D y no sirven para otro)
    scorer        m3di     extractor de vlmfid.eval.attributes (forma, x, y, color)
                  lexicon  atributos categóricos declarados en `attributes`, leídos por léxico
                  none     sin exactitud por atributo (solo métricas de texto)
    attributes    con scorer=lexicon: columna de verdad y sinónimos de cada valor (vlmfid.eval.scorers)
    selection_fallback
                  métrica con que se elige el checkpoint de los VLM si no hay exactitud por atributo
                  (p. ej. val_loss). null = no hay: el ajuste se niega a correr hasta que se decida.

M3DI es el dataset por defecto y su comportamiento no cambia: mismas rutas, mismos nombres de runs,
mismo extractor y mismos prompts.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from ..paths import CONFIGS, GENERATED, resolve

DATASET_CONFIGS = CONFIGS / "datasets"
DEFAULT_DATASET = "m3di"
LAYOUTS = ("m3di", "table")
SCORERS = ("m3di", "lexicon", "none")


@lru_cache(maxsize=None)
def _load(name: str, mtime: float) -> DictConfig:  # mtime en la clave: un YAML editado se vuelve a leer
    spec = OmegaConf.load(DATASET_CONFIGS / f"{name}.yaml")
    validate_spec(spec, name)
    return spec


def load_dataset_spec(name: str | None = None) -> DictConfig:
    """Especificación de un dataset (configs/datasets/<name>.yaml), validada."""
    name = str(name or DEFAULT_DATASET)
    path = DATASET_CONFIGS / f"{name}.yaml"
    if not path.exists():
        avail = sorted(p.stem for p in DATASET_CONFIGS.glob("*.yaml"))
        raise FileNotFoundError(f"No existe {path}. Datasets declarados: {avail}")
    return _load(name, path.stat().st_mtime)


def validate_spec(spec: DictConfig, name: str) -> None:
    if str(spec.get("name")) != name:
        raise ValueError(f"configs/datasets/{name}.yaml: `name` debe ser '{name}' (es '{spec.get('name')}')")
    if spec.get("layout") not in LAYOUTS:
        raise ValueError(f"{name}: layout={spec.get('layout')!r}; opciones {LAYOUTS}")
    if spec.get("scorer") not in SCORERS:
        raise ValueError(f"{name}: scorer={spec.get('scorer')!r}; opciones {SCORERS}")
    if spec.layout == "table" and not spec.get("table"):
        raise ValueError(f"{name}: layout=table requiere la sección `table` (archivo y columnas)")
    if spec.scorer == "lexicon" and not spec.get("attributes"):
        raise ValueError(f"{name}: scorer=lexicon requiere `attributes` (columna y sinónimos de cada valor)")
    if not spec.get("prompts"):
        raise ValueError(f"{name}: falta `prompts` (catálogo de prompts del dataset)")


def dataset_root(name: str | None = None) -> Path:
    """Raíz de los datos crudos de un dataset: la variable `root_env` si está definida, si no `default_root`."""
    spec = load_dataset_spec(name)
    env = spec.get("root_env")
    if env and os.environ.get(str(env)):
        return Path(os.environ[str(env)])
    return resolve(str(spec.default_root))


def prompt_catalog_path(name: str | None = None) -> Path:
    return resolve(str(load_dataset_spec(name).prompts))


def run_prefix(name: str | None) -> str:
    """Prefijo de los exp_id. Vacío para M3DI (los nombres existentes no cambian); para otro dataset,
    "<nombre>_": así sus runs no chocan con los de M3DI ni entran en los glob de los notebooks
    (zeroshot_*_val, finetuned_*_val, train_*)."""
    name = str(name or DEFAULT_DATASET)
    return "" if name == DEFAULT_DATASET else f"{name}_"


def variant_root(name: str | None, variant: str = "base") -> Path:
    """Raíz contra la que se resuelven las `image_path` de una variante (base = datos publicados)."""
    return dataset_root(name) if variant == "base" else GENERATED / variant
