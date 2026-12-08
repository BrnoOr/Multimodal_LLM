"""Composición declarativa de configuraciones (OmegaConf, sin Hydra).

Una configuración resuelta = defaults.yaml
    ⊕ configs/models/<model>.yaml       (en la clave `model`)
    ⊕ <catálogo del dataset>[<prompt>]  (configs/prompts.yaml para M3DI; el de configs/datasets/<data.dataset>.yaml
                                         para otro dataset; la entrada va en la clave `prompt`)
    ⊕ configs/experiments/<exp>.yaml (opcional; puede fijar model, prompt y overrides)
    ⊕ overrides por línea de comandos (sintaxis dotlist: data.limit=100)

exp_id por defecto: [<dataset>_]<stage>_<model.name>_<quant>_<prompt.id>_<split>[_<variant>][_n<limit>]
(la variante solo aparece si no es "base"; el dataset, solo si no es M3DI)

Ejemplos:
    compose(["model=llava_ov", "prompt=p0_minimal", "data.limit=50"])
    compose(["experiment=e01_zeroshot_llava_p1", "infer.batch_size=4"])
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from .paths import CONFIGS

GROUPS = ("model", "prompt")


def as_dict(node) -> dict:
    """Nodo de configuración opcional -> dict de Python.

    Acepta DictConfig, dict común o None (clave ausente o `null` en el YAML). OmegaConf.to_container
    solo acepta objetos de OmegaConf, así que un `cfg.get(clave) or {}` directo falla cuando la
    clave no existe.
    """
    if node is None:
        return {}
    if isinstance(node, DictConfig):
        return OmegaConf.to_container(node, resolve=True) or {}
    return dict(node)
PROMPT_CATALOG = CONFIGS / "prompts.yaml"


def _load_model(name: str) -> DictConfig:
    path = CONFIGS / "models" / f"{name}.yaml"
    if not path.exists():
        avail = sorted(p.stem for p in (CONFIGS / "models").glob("*.yaml"))
        raise FileNotFoundError(f"No existe {path}. Modelos disponibles: {avail}")
    return OmegaConf.load(path)


def prompt_catalog_for(dataset: str | None = None) -> Path:
    """Catálogo de prompts de un dataset. M3DI: configs/prompts.yaml (congelado al cerrar la etapa 1)."""
    if str(dataset or "m3di") == "m3di":
        return PROMPT_CATALOG
    from .data.datasets import prompt_catalog_path

    return prompt_catalog_path(dataset)


def load_prompt_catalog(dataset: str | None = None) -> DictConfig:
    return OmegaConf.load(prompt_catalog_for(dataset))


def _load_prompt(name: str, dataset: str | None = None) -> DictConfig:
    path = prompt_catalog_for(dataset)
    catalog = OmegaConf.load(path)
    if name not in catalog:
        raise FileNotFoundError(f"'{name}' no está en {path}. Prompts: {list(catalog)}")
    entry = catalog[name]
    if entry.get("id") != name:
        raise ValueError(f"{path}: la entrada '{name}' tiene id '{entry.get('id')}'")
    return entry


def dataset_from(kv: dict, base: DictConfig, overrides: DictConfig | None = None) -> str:
    """Dataset efectivo antes de cargar el prompt: CLI (data.dataset=) > experimento > archivo base."""
    if kv.get("data.dataset"):
        return str(kv["data.dataset"])
    ov = as_dict(overrides) if overrides is not None else {}
    if ov.get("data.dataset"):
        return str(ov["data.dataset"])
    return str(OmegaConf.select(base, "data.dataset") or "m3di")


_LOADERS = {"model": _load_model, "prompt": _load_prompt}


def _load_experiment(name_or_path: str) -> DictConfig:
    p = Path(name_or_path)
    if p.suffix != ".yaml":
        p = CONFIGS / "experiments" / f"{name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"No existe el experimento {p}")
    return OmegaConf.load(p)


def compose(args: list[str] | None = None) -> DictConfig:
    args = list(args or [])
    kv = {}
    for a in args:
        if "=" not in a:
            raise ValueError(f"Argumento inválido '{a}': se espera clave=valor")
        k, v = a.split("=", 1)
        kv[k] = v

    cfg = OmegaConf.load(CONFIGS / "defaults.yaml")
    exp_overrides: DictConfig = OmegaConf.create()

    if "experiment" in kv:
        exp = _load_experiment(kv.pop("experiment"))
        for key in ("exp_id", "stage", "model", "prompt"):
            if key in exp:
                cfg[key] = exp[key]
        exp_overrides = exp.get("overrides", OmegaConf.create())

    # selección de grupos (CLI > experimento > defaults)
    for group in GROUPS:
        if group in kv:
            cfg[group] = kv.pop(group)
    model_name, prompt_name = str(cfg.model), str(cfg.prompt)
    cfg.model = _load_model(model_name)
    cfg.prompt = _load_prompt(prompt_name, dataset_from(kv, cfg, exp_overrides))

    # overrides del experimento y luego de la CLI (dotlist)
    for dotted, value in as_dict(exp_overrides).items():
        OmegaConf.update(cfg, dotted, value, merge=True)
    cli = OmegaConf.from_dotlist([f"{k}={v}" for k, v in kv.items()])
    cfg = OmegaConf.merge(cfg, cli)
    check_split_allowed(cfg)

    if cfg.get("exp_id") in (None, "", "null"):
        limit = cfg.data.get("limit")
        variant = cfg.data.get("variant", "base")
        suffix = (f"_{variant}" if variant != "base" else "") + (f"_n{limit}" if limit else "")
        from .data.datasets import run_prefix

        cfg.exp_id = (f"{run_prefix(cfg.data.dataset)}{cfg.stage}_{cfg.model.name}_{cfg.model.quant}_"
                      f"{cfg.prompt.id}_{cfg.data.split}{suffix}")
    if cfg.infer.get("batch_size") is None:
        cfg.infer.batch_size = cfg.model.get("batch_size", 8)
    return cfg


def check_split_allowed(cfg: DictConfig) -> None:
    """Candado de test (CLAUDE.md §3 y §5): test se usa una sola vez, en el reporte final.

    Cualquier configuración con `data.split=test` falla salvo que traiga `allow_test=true`, que solo
    fija `scripts/final_test.py`. Así ninguna cola, prueba de humo o selección puede leer test por
    descuido (docs/auditoria.md, H1).
    """
    if str(cfg.data.get("split")) == "test" and not bool(cfg.get("allow_test", False)):
        raise ValueError(
            "data.split=test está bloqueado: test se evalúa una sola vez con scripts/final_test.py. "
            "Para seleccionar prompts o checkpoints usa data.split=val."
        )


def to_yaml(cfg: DictConfig) -> str:
    return OmegaConf.to_yaml(cfg, resolve=True)
