"""Exactitud por atributo según el dataset (`scorer` en configs/datasets/<nombre>.yaml).

Una sola interfaz para todo lo que puntúa texto (selección de checkpoint, techo del Y-Decoder, score.py):

    scorer = get_scorer(cfg.data.dataset)
    scorer.attributes                  atributos evaluados (vacío si scorer=none)
    scorer.metrics                     atributos + agregados ("attr_mean"; "pos" solo en M3DI)
    scorer.score_texts(texts, records, json_mode)   -> {métrica: exactitud media, "n": ...}
    scorer.extract(text, json_mode)    -> {atributo: valor o None, ...}
    scorer.truth(record)               -> {atributo: valor verdadero}

Implementaciones:
    m3di      vlmfid.eval.attributes, sin cambios (forma, x, y, color; docs/metodologia.md).
    lexicon   atributos categóricos declarados en el YAML. Cada valor canónico tiene una lista de
              expresiones; se busca cada expresión como palabra completa (minúsculas y sin tildes) y el
              valor predicho es el de la PRIMERA mención en el texto. Si dos expresiones empiezan en el
              mismo punto gana la más larga, así "sin hemorragia" (valor "ausente") le gana a "hemorragia"
              (valor "presente"). Es la misma regla de M3DI (primera mención), no una lectura clínica: la
              negación más compleja ("no se observa ... hemorragia") NO se resuelve y debe revisarse a mano
              con ejemplos reales antes de dar los números por buenos (docs/datos_clinicos.md).
    none      sin atributos: solo métricas de texto. Los VLM no pueden elegir checkpoint por exactitud y
              el dataset debe declarar `selection_fallback`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from ..prompts import parse_json_response, strip_think_tags

WORD_RE = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """Minúsculas, sin tildes y con espacios simples (para comparar texto libre con el léxico)."""
    t = unicodedata.normalize("NFKD", str(text).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(t.split())


# ── M3DI ────────────────────────────────────────────────────────────────────────────────────────
class M3DIScorer:
    """Envoltorio de vlmfid.eval.attributes: mismo resultado que antes de existir este módulo."""

    name = "m3di"

    def __init__(self):
        from . import attributes as A

        self._A = A
        self.attributes = tuple(A.ATTRIBUTES)
        self.metrics = tuple(A.METRICS)

    def extract(self, text, json_mode=False):
        return self._A.extract(text, json_mode)

    def truth(self, rec):
        return self._A.truth_from_record(rec)

    def score_texts(self, texts, records, json_mode=False):
        return self._A.score_texts(texts, records, json_mode)


# ── Léxico declarado ────────────────────────────────────────────────────────────────────────────
@dataclass
class LexAttribute:
    name: str
    column: str
    values: dict                       # valor canónico -> [expresiones]
    _patterns: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        if not self.values:
            raise ValueError(f"atributo {self.name}: sin valores")
        seen = {}
        for canon, exprs in self.values.items():
            for e in [canon, *(exprs or [])]:
                f = fold(e)
                if not f:
                    continue
                if seen.get(f, canon) != canon:
                    raise ValueError(f"atributo {self.name}: la expresión '{e}' está en '{seen[f]}' y en '{canon}'")
                seen[f] = canon
        # más largas primero: a igual posición de inicio gana la expresión más larga
        for f, canon in sorted(seen.items(), key=lambda kv: -len(kv[0])):
            self._patterns.append((re.compile(rf"(?<![a-z0-9]){re.escape(f)}(?![a-z0-9])"), canon, len(f)))

    def mentions(self, text: str) -> list[tuple[int, int, str]]:
        """(inicio, -largo, valor) de cada mención, ordenadas por aparición."""
        t = fold(text)
        out = []
        for pat, canon, n in self._patterns:
            out += [(m.start(), -n, canon) for m in pat.finditer(t)]
        out.sort()
        # quita menciones contenidas en otra más larga que empieza antes o en el mismo punto
        kept, end = [], -1
        for s, neg, canon in out:
            if s >= end:
                kept.append((s, neg, canon))
                end = s - neg
        return kept

    def canonical(self, value) -> str | None:
        """Valor de la tabla (verdad) o de una clave JSON -> valor canónico (o None si no se reconoce)."""
        if value is None:
            return None
        f = fold(value)
        for canon, exprs in self.values.items():
            if f in {fold(canon), *(fold(e) for e in (exprs or []))}:
                return canon
        return None


class LexiconScorer:
    name = "lexicon"

    def __init__(self, spec):
        self.attrs = [LexAttribute(str(a.name), str(a.column),
                                   {str(k): [str(x) for x in (v or [])] for k, v in dict(a["values"]).items()})
                      for a in spec.attributes]
        names = [a.name for a in self.attrs]
        if len(set(names)) != len(names):
            raise ValueError(f"atributos repetidos: {names}")
        if "attr_mean" in names:
            raise ValueError("'attr_mean' es un nombre reservado")
        self.attributes = tuple(names)
        self.metrics = self.attributes + ("attr_mean",)

    def extract(self, text, json_mode=False) -> dict:
        clean = strip_think_tags(text or "")
        out = {"n_words": len(WORD_RE.findall(fold(clean))), "json_ok": None}
        if json_mode:
            obj = parse_json_response(clean)
            out["json_ok"] = obj is not None
            obj = {fold(k): v for k, v in (obj or {}).items()}
            for a in self.attrs:
                out[a.name] = a.canonical(obj.get(fold(a.name)))
                out[f"n_{a.name}"] = int(out[a.name] is not None)
            return out
        for a in self.attrs:
            m = a.mentions(clean)
            out[a.name] = m[0][2] if m else None
            out[f"n_{a.name}"] = len({c for _, _, c in m})      # valores distintos mencionados (ambigüedad)
        return out

    def truth(self, rec) -> dict:
        out = {}
        for a in self.attrs:
            src = rec.get("latents_image", {}) | rec.get("latents_text", {})
            if a.column not in src:
                raise KeyError(f"el registro {rec.get('id')} no tiene la columna '{a.column}' ({a.name})")
            v = a.canonical(src[a.column])
            if v is None:
                raise ValueError(f"{rec.get('id')}: valor verdadero '{src[a.column]}' de {a.name} no está en el "
                                 f"léxico ({list(a.values)}); agrégalo a configs/datasets/")
            out[a.name] = v
        return out

    def score(self, ext: dict, truth: dict) -> dict:
        ok = {a: ext[a] is not None and ext[a] == truth[a] for a in self.attributes}
        return ok | {"attr_mean": sum(ok.values()) / len(self.attributes)}

    def score_texts(self, texts, records, json_mode=False) -> dict:
        if len(texts) != len(records):
            raise ValueError(f"{len(texts)} textos para {len(records)} registros")
        if not texts:
            return {m: float("nan") for m in self.metrics} | {"n": 0}
        acc = {m: 0.0 for m in self.metrics}
        for t, r in zip(texts, records):
            s = self.score(self.extract(t, json_mode), self.truth(r))
            for m in self.metrics:
                acc[m] += float(s[m])
        return {m: acc[m] / len(texts) for m in self.metrics} | {"n": len(texts)}


# ── Sin atributos ───────────────────────────────────────────────────────────────────────────────
class NoScorer:
    name = "none"
    attributes: tuple = ()
    metrics: tuple = ()

    def extract(self, text, json_mode=False):
        return {"n_words": len(WORD_RE.findall(fold(strip_think_tags(text or ""))))}

    def truth(self, rec):
        return {}

    def score_texts(self, texts, records, json_mode=False):
        if len(texts) != len(records):
            raise ValueError(f"{len(texts)} textos para {len(records)} registros")
        return {"n": len(texts)}


@lru_cache(maxsize=None)
def _cached(name: str, key):
    from ..data.datasets import load_dataset_spec

    spec = load_dataset_spec(name)
    if spec.scorer == "m3di":
        return M3DIScorer()
    if spec.scorer == "lexicon":
        return LexiconScorer(spec)
    return NoScorer()


def get_scorer(dataset: str | None = None):
    """Evaluador del dataset (por defecto M3DI)."""
    from ..data.datasets import DATASET_CONFIGS, DEFAULT_DATASET

    name = str(dataset or DEFAULT_DATASET)
    path = DATASET_CONFIGS / f"{name}.yaml"
    return _cached(name, path.stat().st_mtime if path.exists() else None)


def dataset_of(cfg) -> str:
    """Dataset de una configuración (o `config.yaml` de un run anterior a este módulo: M3DI)."""
    data = cfg.get("data") if hasattr(cfg, "get") else None
    return str((data.get("dataset") if data is not None else None) or "m3di")
